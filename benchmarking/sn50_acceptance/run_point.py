"""Runs one acceptance point (one node count, one concurrency) with the Kit's own evaluator.

For each repeat it builds a fresh set of unique prompts, runs a warm-up on separate prompts
(results kept apart), then the measured run. Nothing in the Kit is changed: this calls the Kit's
CustomPerformanceEvaluator exactly as its bundle runner does.

The endpoint comes from SAMBANOVA_API_BASE and SAMBANOVA_API_KEY, as for the Kit.

Usage:
    python run_point.py --config configs/qwen3_235b.yaml --nodes 2
    python run_point.py --config configs/qwen3_235b.yaml --nodes 2 --concurrency 8 --repeats 1
    python run_point.py --config configs/qwen3_235b.yaml --nodes 4 --dry-run    # build prompts, send nothing
    python run_point.py --config configs/qwen3_235b.yaml --nodes 4 --deployment <model-deployment>   # check pods first
    python run_point.py --config configs/qwen3_235b.yaml --nodes 4 --prepare-datasets DIR --workers 8

Placement check: with --deployment, the run refuses to start unless the deployment has exactly
--nodes ready rank pods, one per node (and within --allowed-nodes when given), and checks again
after the last repeat. Without --deployment nothing is checked and the manifest says so.
With --forbidden-env A,B it also refuses to start if any of those variables is set in a pod.

Acceptance rate: when the config sets acceptance_probe_requests_per_worker, a short extra run in
the Kit's debugging mode follows the repeats and its mean draft acceptance rate goes into the
manifest. It is not part of the throughput numbers.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import threading
import time
from urllib.parse import urlparse
from typing import Any, Dict, List, Optional

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import cluster  # noqa: E402
from make_dataset import PromptBuilder, load_tokenizer, make_dataset  # noqa: E402


def cache_endpoint_dns(api_base: Optional[str]) -> Optional[str]:
    """Resolve the endpoint's host once and reuse the answer for the rest of the point.

    The Kit opens a new connection per request, so a long point makes thousands of DNS lookups.
    A resolver that fails for a moment (a VPN, for instance) then shows up as failed requests that
    never reached the endpoint. Only lookups of the endpoint's host are cached; a lookup that
    fails is retried a few times before the error is passed on. Returns the host, or None.
    """
    host = urlparse(api_base or '').hostname
    if not host:
        return None
    original = socket.getaddrinfo
    if getattr(original, '_endpoint_dns_cache', False):
        return host
    cache: Dict[Any, Any] = {}
    lock = threading.Lock()

    def cached(name: Any, *args: Any, **kwargs: Any) -> Any:
        if name != host:
            return original(name, *args, **kwargs)
        key = (args, tuple(sorted(kwargs.items())))
        with lock:
            if key in cache:
                return cache[key]
        last: Optional[Exception] = None
        for attempt in range(5):
            try:
                answer = original(name, *args, **kwargs)
            except socket.gaierror as e:
                last = e
                time.sleep(0.5 * (attempt + 1))
                continue
            with lock:
                cache[key] = answer
            return answer
        assert last is not None
        raise last

    cached._endpoint_dns_cache = True  # type: ignore[attr-defined]
    socket.getaddrinfo = cached  # type: ignore[assignment]
    return host


def load_config(path: str) -> Dict[str, Any]:
    with open(path) as fh:
        cfg: Dict[str, Any] = yaml.safe_load(fh)
    cfg['_config_path'] = os.path.abspath(path)
    return cfg


def git_info() -> Dict[str, str]:
    def run(*args: str) -> str:
        try:
            return subprocess.check_output(['git', *args], cwd=HERE, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return ''

    return {
        'commit': run('rev-parse', 'HEAD'),
        'branch': run('rev-parse', '--abbrev-ref', 'HEAD'),
        'dirty': run('status', '--porcelain'),
    }


def run_kit(
    cfg: Dict[str, Any],
    dataset: str,
    concurrency: int,
    results_dir: str,
    metadata: Dict[str, Any],
    debug_mode: bool = False,
) -> Dict[str, Any]:
    """One Kit custom-mode run. Returns the paths of the files the Kit wrote."""
    from benchmarking.benchmarking_tools.kit.src.job_kwargs import build_job_kwargs
    from benchmarking.benchmarking_tools.kit.src.performance_evaluation import CustomPerformanceEvaluator

    job = {
        'mode': 'custom',
        'model_name': cfg['model_name'],
        'input_file_path': dataset,
        'num_concurrent_requests': concurrency,
        'num_output_tokens': cfg['output_tokens'],
        'sampling_params': dict(cfg.get('sampling_params') or {}),
        'results_dir': results_dir,
        'timeout': cfg.get('timeout_s', 3600),
        'llm_api': 'sncloud',
        'user_metadata': metadata,
        'num_warmup_requests': 0,  # warm-up is a separate run on separate prompts
        # The Kit's debugging mode asks the server for extra usage fields (the draft acceptance rate).
        'use_debugging_mode': debug_mode,
    }
    constructor_kwargs, run_kwargs = build_job_kwargs(job, 'custom')
    evaluator = CustomPerformanceEvaluator(**constructor_kwargs)
    evaluator.run_benchmark(**run_kwargs)
    return {
        'summary_file': getattr(evaluator, 'summary_file_path', None),
        'requests_file': getattr(evaluator, 'individual_responses_file_path', None),
        'run_uuid': str(evaluator.run_uuid),
    }


def acceptance_probe(
    builder: PromptBuilder,
    cfg: Dict[str, Any],
    point_dir: str,
    ds_dir: str,
    concurrency: int,
    tag: str,
    workers: int,
    meta: Dict[str, Any],
) -> Dict[str, Any]:
    """A short extra run in the Kit's debugging mode, on its own prompts, to read the draft
    acceptance rate. Kept out of runs.jsonl so it never enters the throughput numbers."""
    n = concurrency * int(cfg['acceptance_probe_requests_per_worker'])
    path = os.path.join(ds_dir, 'acceptance_probe.jsonl')
    make_dataset(builder, n, cfg['input_tokens'], f'{tag}-probe', path, workers=workers)
    files = run_kit(
        cfg, path, concurrency, os.path.join(point_dir, 'acceptance_probe'), {**meta, 'sn50_phase': 'probe'}, True
    )
    rates: List[float] = []
    if files.get('requests_file') and os.path.exists(files['requests_file']):
        with open(files['requests_file']) as fh:
            rates = [float(r['acceptance_rate']) for r in json.load(fh) if r.get('acceptance_rate') is not None]
    return {
        'requests': n,
        'requests_with_rate': len(rates),
        'acceptance_rate_mean': sum(rates) / len(rates) if rates else None,
        'acceptance_rate_min': min(rates) if rates else None,
        'acceptance_rate_max': max(rates) if rates else None,
        **files,
    }


def dataset_paths(ds_dir: str, r: int) -> Dict[str, str]:
    return {
        'warmup': os.path.join(ds_dir, f'r{r}_warmup.jsonl'),
        'measured': os.path.join(ds_dir, f'r{r}_measured.jsonl'),
    }


def _lines(path: str) -> int:
    with open(path) as fh:
        return sum(1 for line in fh if line.strip())


def prepare_datasets(
    builder: PromptBuilder,
    cfg: Dict[str, Any],
    ds_dir: str,
    repeats: int,
    n_warmup: int,
    n_measured: int,
    tag: str,
    workers: int,
) -> List[Dict[str, Dict[str, Any]]]:
    """Builds (or reuses, when the files exist with the right number of prompts) the warm-up and
    measured datasets of every repeat. Prompts are unique per `tag` and repeat."""
    out = []
    for r in range(1, repeats + 1):
        paths = dataset_paths(ds_dir, r)
        info: Dict[str, Dict[str, Any]] = {}
        for phase, n in (('warmup', n_warmup), ('measured', n_measured)):
            path = paths[phase]
            info_path = path + '.info.json'
            if n and os.path.exists(path) and os.path.exists(info_path) and _lines(path) == n:
                with open(info_path) as fh:
                    old = json.load(fh)
                same = (
                    old.get('input_tokens_target') == cfg['input_tokens']
                    and old.get('tokenizer') == builder.tok.name_or_path
                    and old.get('count_mode') == builder.count_mode
                    and old.get('min_tokens') == old.get('max_tokens') == cfg['input_tokens']
                )
                if same:
                    info[phase] = {**old, 'path': path, 'reused': True}
                    continue
            if not n:
                info[phase] = {'path': None, 'num_prompts': 0}
                continue
            nonce = f'{tag}-r{r}' + ('-warmup' if phase == 'warmup' else '')
            built = make_dataset(builder, n, cfg['input_tokens'], nonce, path, workers=workers)
            with open(info_path, 'w') as fh:
                json.dump(built, fh)
            info[phase] = built
        out.append(info)
        reused = ' (reused)' if all(v.get('reused') for v in info.values() if v.get('num_prompts')) else ''
        print(f'[repeat {r}/{repeats}] prompts ready{reused}: warm-up {n_warmup}, measured {n_measured}', flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', required=True)
    p.add_argument('--nodes', type=int, required=True, help='Nodes deployed for this point (all instances together)')
    p.add_argument('--concurrency', type=int, help='Total concurrency; default from the config')
    p.add_argument('--repeats', type=int, help='Override the config')
    p.add_argument('--requests-per-worker', type=int, help='Override the config')
    p.add_argument('--note', default='', help='Free text stored with the run, e.g. build or bundle name')
    p.add_argument('--dry-run', action='store_true', help='Build the prompts and print the plan; send nothing')
    p.add_argument('--results-dir', help='Folder for this point (default: <results_root>/<label>)')
    p.add_argument('--datasets', help='Dataset folder to reuse or fill (default: <point folder>/datasets)')
    p.add_argument('--prepare-datasets', metavar='DIR', help='Only build the datasets into DIR, then exit')
    p.add_argument('--tag', help='Unique tag for the prompts (default: from label, time, nodes, concurrency)')
    p.add_argument('--workers', type=int, default=1, help='Processes building prompts')
    p.add_argument('--delete-datasets', action='store_true', help='Delete the datasets after the point ran')
    p.add_argument('--deployment', help='ModelDeployment to check before and after: exactly --nodes ready pods')
    p.add_argument('--namespace', default='sambastack')
    p.add_argument('--allowed-nodes', help='Comma-separated node names the pods must stay within')
    p.add_argument(
        '--forbidden-env',
        help='Comma-separated environment variables that must not be set in the pods (profiling, debug)',
    )
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.nodes % cfg['nodes_per_instance']:
        sys.exit(f'--nodes must be a multiple of {cfg["nodes_per_instance"]} for {cfg["label"]}')
    instances = args.nodes // cfg['nodes_per_instance']
    concurrency = args.concurrency or cfg['concurrency_per_instance'] * instances
    repeats = args.repeats or cfg['repeats']
    rpw = args.requests_per_worker or cfg['requests_per_worker']
    n_measured = concurrency * rpw
    n_warmup = concurrency * cfg.get('warmup_requests_per_worker', 1)

    stamp = dt.datetime.now().strftime('%Y%m%d-%H%M%S')
    tag = args.tag or f'{cfg["label"]}-{stamp}-n{args.nodes}-c{concurrency}'

    if args.prepare_datasets:
        builder = PromptBuilder(load_tokenizer(cfg['tokenizer']), cfg.get('count_mode', 'chat'))
        prepare_datasets(builder, cfg, args.prepare_datasets, repeats, n_warmup, n_measured, tag, args.workers)
        print(f'Datasets in {args.prepare_datasets}')
        return

    results_root = os.path.normpath(os.path.join(HERE, cfg['results_root']))
    parent = os.path.abspath(args.results_dir) if args.results_dir else os.path.join(results_root, cfg['label'])
    point_dir = os.path.join(parent, f'{stamp}_n{args.nodes}_c{concurrency}')
    os.makedirs(point_dir, exist_ok=True)
    allowed = [n for n in (args.allowed_nodes or '').split(',') if n] or None

    plan = {
        'label': cfg['label'],
        'model_name': cfg['model_name'],
        'nodes': args.nodes,
        'instances': instances,
        'concurrency': concurrency,
        'repeats': repeats,
        'measured_requests_per_repeat': n_measured,
        'warmup_requests_per_repeat': n_warmup,
        'input_tokens': cfg['input_tokens'],
        'output_tokens': cfg['output_tokens'],
        'endpoint': os.environ.get('SAMBANOVA_API_BASE', '(Kit default)'),
        'point_dir': point_dir,
    }
    print(json.dumps(plan, indent=2))
    if not args.dry_run and not os.environ.get('SAMBANOVA_API_KEY'):
        sys.exit('SAMBANOVA_API_KEY is not set')

    dns_cached_host = None if args.dry_run else cache_endpoint_dns(os.environ.get('SAMBANOVA_API_BASE'))
    forbidden = [n for n in (args.forbidden_env or '').split(',') if n]
    if forbidden and not args.deployment:
        sys.exit('--forbidden-env needs --deployment')
    placement_before: Optional[Dict[str, Any]] = None
    if args.deployment and not args.dry_run:
        try:
            placement_before = cluster.check_placement(args.deployment, args.namespace, args.nodes, allowed)
        except cluster.KubectlError as e:
            if not os.listdir(point_dir):
                os.rmdir(point_dir)
            sys.exit(f'Placement check failed, not measuring: {e}')
        print(f'Placement OK: {placement_before["ready_pods"]} pods on {", ".join(placement_before["hosts"])}')
        if forbidden:
            try:
                found = cluster.forbidden_env(args.deployment, args.namespace, forbidden)
            except cluster.KubectlError as e:
                found = {'(could not read the pods)': [str(e)]}
            if found:
                if not os.listdir(point_dir):
                    os.rmdir(point_dir)
                detail = '; '.join(f'{pod}: {", ".join(v)}' for pod, v in sorted(found.items()))
                sys.exit(f'Environment check failed, not measuring: {detail}')
            print(f'Environment OK: none of {", ".join(forbidden)} set in the pods')
    elif not args.dry_run:
        print('Note: no --deployment given, so the number of nodes serving this point is not checked.')

    manifest = {
        'plan': plan,
        'config': {k: v for k, v in cfg.items() if not k.startswith('_')},
        'config_path': cfg['_config_path'],
        'note': args.note,
        'git': git_info(),
        'python': sys.version.split()[0],
        'host': platform.node(),
        'started_at': dt.datetime.now().isoformat(),
        'command': ' '.join(sys.argv),
        'dry_run': args.dry_run,
        'placement_before': placement_before,
        'placement_checked': placement_before is not None,
        'forbidden_env_checked': forbidden if placement_before is not None else [],
        'endpoint_dns_cached_for': dns_cached_host,
    }
    with open(os.path.join(point_dir, 'manifest.json'), 'w') as fh:
        json.dump(manifest, fh, indent=2)

    builder = PromptBuilder(load_tokenizer(cfg['tokenizer']), cfg.get('count_mode', 'chat'))
    index_path = os.path.join(point_dir, 'runs.jsonl')
    ds_dir = os.path.abspath(args.datasets) if args.datasets else os.path.join(point_dir, 'datasets')
    datasets = prepare_datasets(builder, cfg, ds_dir, repeats, n_warmup, n_measured, tag, args.workers)

    for r in range(1, repeats + 1):
        warm, meas = datasets[r - 1]['warmup'], datasets[r - 1]['measured']
        if args.dry_run:
            continue

        meta = {'sn50_label': cfg['label'], 'sn50_nodes': args.nodes, 'sn50_concurrency': concurrency, 'sn50_repeat': r}
        if n_warmup:
            print(f'[repeat {r}/{repeats}] warm-up')
            run_kit(cfg, warm['path'], concurrency, os.path.join(point_dir, 'warmup'), {**meta, 'sn50_phase': 'warmup'})

        print(f'[repeat {r}/{repeats}] measured run')
        t0 = dt.datetime.now().isoformat()
        files = run_kit(
            cfg, meas['path'], concurrency, os.path.join(point_dir, 'runs'), {**meta, 'sn50_phase': 'measured'}
        )
        entry = {
            **meta,
            'model_name': cfg['model_name'],
            'instances': instances,
            'input_tokens': cfg['input_tokens'],
            'output_tokens': cfg['output_tokens'],
            'started_at': t0,
            'finished_at': dt.datetime.now().isoformat(),
            'dataset': meas,
            **files,
        }
        with open(index_path, 'a') as fh:
            fh.write(json.dumps(entry) + '\n')

        if r < repeats:
            time.sleep(cfg.get('cooldown_s', 0))

    if cfg.get('acceptance_probe_requests_per_worker') and not args.dry_run:
        print('Acceptance-rate probe (debugging mode, not part of the throughput runs)')
        meta = {'sn50_label': cfg['label'], 'sn50_nodes': args.nodes, 'sn50_concurrency': concurrency}
        try:
            probe = acceptance_probe(builder, cfg, point_dir, ds_dir, concurrency, tag, args.workers, meta)
        except Exception as e:  # the probe must never cost the measured runs
            probe = {'error': str(e)}
        manifest['acceptance_probe'] = probe
        print(f'Acceptance-rate probe: {json.dumps({k: v for k, v in probe.items() if not k.endswith("_file")})}')

    manifest['finished_at'] = dt.datetime.now().isoformat()
    exit_code = 0
    if placement_before is not None:
        # Catch anything that changed the serving set during the run (autoscaling, a restarted pod).
        try:
            after = cluster.check_placement(args.deployment, args.namespace, args.nodes, allowed)
            manifest['placement_after'] = after
            if after['nodes'] != placement_before['nodes']:
                manifest['placement_changed'] = True
                exit_code = 3
        except cluster.KubectlError as e:
            manifest['placement_after'] = {'error': str(e)}
            manifest['placement_changed'] = True
            exit_code = 3
    with open(os.path.join(point_dir, 'manifest.json'), 'w') as fh:
        json.dump(manifest, fh, indent=2)
    if args.delete_datasets and not args.dry_run:
        shutil.rmtree(ds_dir, ignore_errors=True)
    print(f'Done. Results in {point_dir}')
    if exit_code:
        print(f'Placement changed during the run (see manifest.json): {point_dir}', file=sys.stderr)
        sys.exit(exit_code)


if __name__ == '__main__':
    main()
