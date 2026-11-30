"""Runs one acceptance point (one node count, one concurrency) with the Kit's own evaluator.

For each repeat it builds a fresh set of unique prompts, runs a warm-up on separate prompts
(results kept apart), then the measured run. Nothing in the Kit is changed: this calls the Kit's
CustomPerformanceEvaluator exactly as its bundle runner does.

The endpoint comes from SAMBANOVA_API_BASE and SAMBANOVA_API_KEY, as for the Kit.

Usage:
    python run_point.py --config configs/qwen3_235b.yaml --nodes 2
    python run_point.py --config configs/qwen3_235b.yaml --nodes 2 --concurrency 8 --repeats 1
    python run_point.py --config configs/qwen3_235b.yaml --nodes 4 --dry-run    # build prompts, send nothing
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import subprocess
import sys
import time
from typing import Any, Dict

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from make_dataset import PromptBuilder, load_tokenizer, make_dataset  # noqa: E402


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
    cfg: Dict[str, Any], dataset: str, concurrency: int, results_dir: str, metadata: Dict[str, Any]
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
    }
    constructor_kwargs, run_kwargs = build_job_kwargs(job, 'custom')
    evaluator = CustomPerformanceEvaluator(**constructor_kwargs)
    evaluator.run_benchmark(**run_kwargs)
    return {
        'summary_file': getattr(evaluator, 'summary_file_path', None),
        'requests_file': getattr(evaluator, 'individual_responses_file_path', None),
        'run_uuid': str(evaluator.run_uuid),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', required=True)
    p.add_argument('--nodes', type=int, required=True, help='Nodes deployed for this point (all instances together)')
    p.add_argument('--concurrency', type=int, help='Total concurrency; default from the config')
    p.add_argument('--repeats', type=int, help='Override the config')
    p.add_argument('--requests-per-worker', type=int, help='Override the config')
    p.add_argument('--note', default='', help='Free text stored with the run, e.g. build or bundle name')
    p.add_argument('--dry-run', action='store_true', help='Build the prompts and print the plan; send nothing')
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
    results_root = os.path.normpath(os.path.join(HERE, cfg['results_root']))
    point_dir = os.path.join(results_root, cfg['label'], f'{stamp}_n{args.nodes}_c{concurrency}')
    os.makedirs(point_dir, exist_ok=True)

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
    }
    with open(os.path.join(point_dir, 'manifest.json'), 'w') as fh:
        json.dump(manifest, fh, indent=2)

    builder = PromptBuilder(load_tokenizer(cfg['tokenizer']), cfg.get('count_mode', 'chat'))
    index_path = os.path.join(point_dir, 'runs.jsonl')

    for r in range(1, repeats + 1):
        nonce = f'{cfg["label"]}-{stamp}-n{args.nodes}-c{concurrency}-r{r}'
        ds_dir = os.path.join(point_dir, 'datasets')
        warm = make_dataset(
            builder, n_warmup, cfg['input_tokens'], nonce + '-warmup', os.path.join(ds_dir, f'r{r}_warmup.jsonl')
        )
        meas = make_dataset(
            builder, n_measured, cfg['input_tokens'], nonce, os.path.join(ds_dir, f'r{r}_measured.jsonl')
        )
        print(f'[repeat {r}/{repeats}] prompts ready: warm-up {warm["num_prompts"]}, measured {meas["num_prompts"]}')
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

    manifest['finished_at'] = dt.datetime.now().isoformat()
    with open(os.path.join(point_dir, 'manifest.json'), 'w') as fh:
        json.dump(manifest, fh, indent=2)
    print(f'Done. Results in {point_dir}')


if __name__ == '__main__':
    main()
