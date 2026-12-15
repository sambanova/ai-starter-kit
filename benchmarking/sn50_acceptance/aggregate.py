"""Turns the Kit's raw run files into the validation report tables.

Reads every point folder written by run_point.py (its runs.jsonl points at the Kit's
`_individual_responses.json` files) and writes:

  requests.csv   one row per request, with run tags and validity checks
  runs.csv       one row per measured run (repeat)
  points.csv     one row per node count and concurrency: mean, max, min, variation, efficiency
  table2_<label>.md / .csv   the template's Table 2, one row per node count
  table1.md      the template's Table 1, if --environment is given

Definitions (also written at the foot of each table):
  throughput     tokens / seconds, all requests together. "total" = input + output, "output" = output only
  steady window  from the first refill (start of request number C+1, C = concurrency) to the last
                 moment all C workers were busy; input tokens are spread over each request's
                 prefill (start to first token) and output tokens over its decode (first token to end)
  variation      (max - min) / mean across repeats
  efficiency     mean at N nodes / (N / base_nodes x mean at base_nodes)

Usage:
    python aggregate.py ../data/sn50_acceptance/qwen3-235b
    python aggregate.py ../data/sn50_acceptance/qwen3-235b --metric whole_total --environment environment.yaml
    python aggregate.py ../data/sn50_acceptance/llama31-405b/<point> --config configs/llama31_405b.local.yaml
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import statistics
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml

METRICS = ('steady_total', 'steady_output', 'whole_total', 'whole_output')


# ---------- per request ----------


def _clock_s(value: Any) -> Optional[float]:
    """Kit timestamps are wall-clock strings 'HH:MM:SS.ffffff' (no date)."""
    if not value:
        return None
    try:
        h, m, s = str(value).split(':')
        return int(h) * 3600 + int(m) * 60 + float(s)
    except ValueError:
        return None


def _num(value: Any) -> Optional[float]:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def load_requests(path: str, input_target: int, output_target: int, input_tolerance: float) -> List[Dict[str, Any]]:
    with open(path) as fh:
        raw = json.load(fh)
    rows = []
    for i, r in enumerate(raw):
        start = _clock_s(r.get('start_time'))
        e2e = _num(r.get('client_end_to_end_latency_s'))
        end = start + e2e if (start is not None and e2e is not None) else _clock_s(r.get('end_time'))
        ttft = _num(r.get('client_ttft_s'))
        err = r.get('error_code')
        n_in = _num(r.get('server_number_input_tokens'))
        n_in = n_in if n_in is not None else _num(r.get('number_input_tokens'))
        n_out = _num(r.get('server_number_output_tokens'))
        n_out = n_out if n_out is not None else _num(r.get('number_output_tokens'))
        ok = err in (None, '', 0) and n_out is not None
        rows.append(
            {
                'idx': i,
                'start_s': start,
                'end_s': end,
                'ttft_s': ttft,
                'e2e_s': e2e,
                'server_ttft_s': _num(r.get('server_ttft_s')),
                'input_tokens': n_in,
                'output_tokens': n_out,
                'cached_tokens': _num(r.get('server_number_cached_tokens')) or 0,
                'acceptance_rate': _num(r.get('acceptance_rate')),
                'out_tps_per_request': _num(r.get('server_output_token_per_s_per_request'))
                or _num(r.get('client_output_token_per_s_per_request')),
                'error_code': err,
                'error_msg': (r.get('error_msg') or '')[:200],
                'ok': ok,
                'truncated': ok and int(n_out or 0) != output_target,
                'input_off': ok and n_in is not None and abs(n_in - input_target) > input_tolerance * input_target,
            }
        )
    # Kit timestamps carry no date: unwrap a run that crosses midnight.
    starts = [r['start_s'] for r in rows if r['start_s'] is not None]
    if starts and max(starts) - min(starts) > 12 * 3600:
        for r in rows:
            for k in ('start_s', 'end_s'):
                if r[k] is not None and r[k] < 12 * 3600:
                    r[k] += 86400
    return rows


# ---------- per run ----------


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _spread(tokens: float, t0: float, t1: float, w0: float, w1: float) -> float:
    """Share of `tokens` produced inside [w0, w1], assuming a constant rate over [t0, t1]."""
    if t1 <= t0:
        return tokens if w0 <= t0 <= w1 else 0.0
    return tokens * _overlap(t0, t1, w0, w1) / (t1 - t0)


def steady_window(rows: List[Dict[str, Any]], concurrency: int) -> Optional[Tuple[float, float]]:
    timed = [r for r in rows if r['start_s'] is not None and r['end_s'] is not None]
    if len(timed) <= concurrency:
        return None
    starts = sorted(r['start_s'] for r in timed)
    w0 = starts[concurrency]  # first refill: every worker has finished one request
    events = sorted([(r['start_s'], 1) for r in timed] + [(r['end_s'], -1) for r in timed], key=lambda e: (e[0], e[1]))
    inflight, w1 = 0, None
    for t, d in events:
        if d == -1 and inflight == concurrency:
            w1 = t  # last moment the pool was full
        inflight += d
    if w1 is None or w1 <= w0:
        return None
    return w0, w1


def summarize_run(rows: List[Dict[str, Any]], concurrency: int) -> Dict[str, Any]:
    ok = [r for r in rows if r['ok'] and r['start_s'] is not None and r['end_s'] is not None]
    out: Dict[str, Any] = {
        'requests': len(rows),
        'ok': len(ok),
        'errors': sum(1 for r in rows if not r['ok']),
        'truncated': sum(1 for r in rows if r['truncated']),
        'input_off': sum(1 for r in rows if r['input_off']),
        'cached_tokens': sum(r['cached_tokens'] for r in rows),
    }
    if not ok:
        return out
    ins = [r['input_tokens'] or 0 for r in ok]
    outs = [r['output_tokens'] or 0 for r in ok]
    out.update(
        {
            'input_tokens_min': min(ins),
            'input_tokens_max': max(ins),
            'output_tokens_min': min(outs),
            'output_tokens_max': max(outs),
        }
    )

    t0, t1 = min(r['start_s'] for r in ok), max(r['end_s'] for r in ok)
    dur = t1 - t0
    out['whole_duration_s'] = round(dur, 3)
    out['whole_total'] = (sum(ins) + sum(outs)) / dur if dur > 0 else None
    out['whole_output'] = sum(outs) / dur if dur > 0 else None

    win = steady_window(rows, concurrency)
    if win:
        w0, w1 = win
        tin = tout = 0.0
        for r in ok:
            first = r['start_s'] + (r['ttft_s'] or 0.0)
            tin += _spread(r['input_tokens'] or 0, r['start_s'], first, w0, w1)
            tout += _spread(r['output_tokens'] or 0, first, r['end_s'], w0, w1)
        span = w1 - w0
        out.update(
            {
                'steady_window_s': round(span, 3),
                'steady_share_of_run': round(span / dur, 3) if dur else None,
                'steady_total': (tin + tout) / span,
                'steady_output': tout / span,
            }
        )
    else:
        out.update({'steady_window_s': None, 'steady_share_of_run': None, 'steady_total': None, 'steady_output': None})

    ttfts = [r['ttft_s'] for r in ok if r['ttft_s'] is not None]
    rates = [r['out_tps_per_request'] for r in ok if r['out_tps_per_request'] is not None]
    ars = [r['acceptance_rate'] for r in ok if r['acceptance_rate'] is not None]
    out['ttft_p50_s'] = statistics.median(ttfts) if ttfts else None
    out['out_tps_per_request_p50'] = statistics.median(rates) if rates else None
    out['acceptance_rate_mean'] = statistics.mean(ars) if ars else None
    return out


# ---------- per point ----------


def stats(values: List[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {'mean': None, 'max': None, 'min': None, 'variation': None}
    mean = statistics.mean(values)
    return {
        'mean': mean,
        'max': max(values),
        'min': min(values),
        'variation': (max(values) - min(values)) / mean if mean else None,
    }


def point_flags(p: Dict[str, Any], output_target: int) -> List[str]:
    flags = []
    if p['errors']:
        flags.append(f'{p["errors"]} errors')
    if p['truncated']:
        flags.append(f'{p["truncated"]} outputs not {output_target} tokens')
    if p['input_off']:
        flags.append(f'{p["input_off"]} inputs off target')
    if p['cached_tokens']:
        flags.append(f'{int(p["cached_tokens"])} cached prompt tokens')
    if p['repeats'] < 3:
        flags.append(f'only {p["repeats"]} repeat(s)')
    if p.get('steady_share_min') is not None and p['steady_share_min'] < 0.5:
        flags.append('steady window under half the run')
    return flags


# ---------- io ----------


def find_points(paths: Iterable[str]) -> List[str]:
    found = []
    for path in paths:
        found += [os.path.dirname(f) for f in glob.glob(os.path.join(path, '**', 'runs.jsonl'), recursive=True)]
    return sorted(set(found))


def write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    keys: List[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def fmt(v: Any, kind: str = 'num') -> str:
    if v is None:
        return 'n/a'
    if kind == 'pct':
        return f'{v * 100:.2f}%'
    return f'{v:,.0f}' if abs(v) >= 100 else f'{v:,.2f}'


def render_table1(env_path: str) -> str:
    with open(env_path) as fh:
        env = yaml.safe_load(fh)
    lines = [
        f'Table 1: Validation environment ({env.get("title", "")})',
        '',
        '| Component | Version / Description |',
        '|---|---|',
    ]
    for k, v in env.get('components', {}).items():
        lines.append(f'| {k} | {v} |')
    return '\n'.join(lines) + '\n'


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('paths', nargs='+', help='Folders to search for run_point.py output (searched recursively)')
    p.add_argument('--out', help='Output folder (default: <first path>/report)')
    p.add_argument(
        '--metric', choices=METRICS, default='steady_total', help='Throughput used in Table 2 (default: %(default)s)'
    )
    p.add_argument(
        '--input-tolerance',
        type=float,
        default=0.01,
        help='Allowed relative gap between server and target input tokens',
    )
    p.add_argument('--environment', help='YAML with the Table 1 components')
    p.add_argument(
        '--config',
        action='append',
        default=[],
        help='Config YAML (e.g. configs/<model>.local.yaml) whose target_tokens_per_s replaces the one recorded '
        'in the manifests of the same label. Nothing else is read from it. Repeat for several models.',
    )
    args = p.parse_args()

    out_dir = args.out or os.path.join(args.paths[0], 'report')
    os.makedirs(out_dir, exist_ok=True)

    all_requests: List[Dict[str, Any]] = []
    all_runs: List[Dict[str, Any]] = []
    configs: Dict[str, Dict[str, Any]] = {}
    for point_dir in find_points(args.paths):
        with open(os.path.join(point_dir, 'manifest.json')) as fh:
            manifest = json.load(fh)
        cfg = manifest['config']
        configs[cfg['label']] = cfg
        probe_rate = (manifest.get('acceptance_probe') or {}).get('acceptance_rate_mean')
        with open(os.path.join(point_dir, 'runs.jsonl')) as fh:
            entries = [json.loads(line) for line in fh if line.strip()]
        for e in entries:
            req_file = e['requests_file']
            if not os.path.isabs(req_file) or not os.path.exists(req_file):
                req_file = os.path.join(point_dir, 'runs', os.path.basename(req_file))
            rows = load_requests(req_file, e['input_tokens'], e['output_tokens'], args.input_tolerance)
            tags = {
                'label': e['sn50_label'],
                'nodes': e['sn50_nodes'],
                'concurrency': e['sn50_concurrency'],
                'repeat': e['sn50_repeat'],
                'run_uuid': e.get('run_uuid'),
                'point_dir': os.path.basename(point_dir),
            }
            all_requests += [{**tags, **r} for r in rows]
            run = {**tags, 'started_at': e.get('started_at'), **summarize_run(rows, e['sn50_concurrency'])}
            # The throughput runs do not ask for the acceptance rate; a point may carry a separate
            # probe (run_point.py). Say which one the number comes from.
            run['acceptance_rate_source'] = 'run' if run.get('acceptance_rate_mean') is not None else ''
            if run.get('acceptance_rate_mean') is None and probe_rate is not None:
                run['acceptance_rate_mean'], run['acceptance_rate_source'] = probe_rate, 'probe'
            all_runs.append(run)

    if not all_runs:
        raise SystemExit('No runs found. Point this at a folder that contains run_point.py output.')

    # Targets can be set after measuring (they may live only in a local config). Everything else
    # stays as recorded in the manifests, so the numbers describe what was actually run.
    for path in args.config:
        with open(path) as fh:
            override = yaml.safe_load(fh)
        if override.get('label') not in configs:
            raise SystemExit(f'{path}: label {override.get("label")!r} matches no measured point')
        configs[override['label']] = {
            **configs[override['label']],
            'target_tokens_per_s': override.get('target_tokens_per_s'),
        }

    groups: Dict[Tuple[str, int, int], List[Dict[str, Any]]] = defaultdict(list)
    for r in all_runs:
        groups[(r['label'], r['nodes'], r['concurrency'])].append(r)

    points = []
    for (label, nodes, conc), runs in sorted(groups.items()):
        vals = [r[args.metric] for r in runs if r.get(args.metric) is not None]
        s = stats(vals)
        out_vals = [
            r[args.metric.replace('total', 'output')]
            for r in runs
            if r.get(args.metric.replace('total', 'output')) is not None
        ]
        shares = [r['steady_share_of_run'] for r in runs if r.get('steady_share_of_run') is not None]
        ars = [r['acceptance_rate_mean'] for r in runs if r.get('acceptance_rate_mean') is not None]
        points.append(
            {
                'label': label,
                'nodes': nodes,
                'concurrency': conc,
                'metric': args.metric,
                'repeats': len(vals),
                **s,
                'output_only_mean': statistics.mean(out_vals) if out_vals else None,
                'errors': sum(r['errors'] for r in runs),
                'truncated': sum(r['truncated'] for r in runs),
                'input_off': sum(r['input_off'] for r in runs),
                'cached_tokens': sum(r['cached_tokens'] for r in runs),
                'steady_share_min': min(shares) if shares else None,
                'acceptance_rate_mean': statistics.mean(ars) if ars else None,
            }
        )

    # Table 2: one row per node count, using the concurrency with the highest mean (the knee).
    tables: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for label in sorted({pt['label'] for pt in points}):
        cfg = configs.get(label, {})
        base_nodes = cfg.get('base_nodes')
        best: Dict[int, Dict[str, Any]] = {}
        for pt in points:
            if pt['label'] == label and pt['mean'] is not None:
                if pt['nodes'] not in best or pt['mean'] > best[pt['nodes']]['mean']:
                    best[pt['nodes']] = pt
        base = best.get(base_nodes) if base_nodes else None
        for nodes in sorted(best):
            pt = dict(best[nodes])
            if base and base['mean'] and base_nodes:
                pt['scaling_efficiency'] = (
                    None if nodes == base_nodes else pt['mean'] / (nodes / base_nodes * base['mean'])
                )
            else:
                pt['scaling_efficiency'] = None
            target = cfg.get('target_tokens_per_s')
            pt['target'] = target * nodes / base_nodes if (target and base_nodes) else None
            pt['flags'] = '; '.join(point_flags(pt, cfg.get('output_tokens', 0)))
            tables[label].append(pt)

    for pt in points:
        pt['flags'] = '; '.join(point_flags(pt, configs.get(pt['label'], {}).get('output_tokens', 0)))

    write_csv(os.path.join(out_dir, 'requests.csv'), all_requests)
    write_csv(os.path.join(out_dir, 'runs.csv'), all_runs)
    write_csv(os.path.join(out_dir, 'points.csv'), points)

    for label, rows in tables.items():
        cfg = configs.get(label, {})
        write_csv(os.path.join(out_dir, f'table2_{label}.csv'), rows)
        unit = 'input + output' if 'total' in args.metric else 'output only'
        window = 'steady window' if args.metric.startswith('steady') else 'whole run'
        model = cfg.get('model_name', label)
        header = [
            'Nodes', 'Concurrency', 'Repeats', 'Mean', 'Max', 'Min', 'Variation',
            'Scaling efficiency', 'Target', 'Output-only mean', 'Flags',
        ]  # fmt: skip
        lines = [
            f'Table 2: {model} on SN50 (tokens/s, {unit}, {window})',
            '',
            '| ' + ' | '.join(header) + ' |',
            '|' + '---:|' * (len(header) - 1) + '---|',
        ]
        for r in rows:
            eff = 'N/A' if r['nodes'] == cfg.get('base_nodes') else fmt(r['scaling_efficiency'], 'pct')
            cells = [
                r['nodes'], r['concurrency'], r['repeats'], fmt(r['mean']), fmt(r['max']), fmt(r['min']),
                fmt(r['variation'], 'pct'), eff, fmt(r['target']), fmt(r['output_only_mean']), r['flags'] or 'clean',
            ]  # fmt: skip
            lines.append('| ' + ' | '.join(str(c) for c in cells) + ' |')
        lines += [
            '',
            f'Workload: {cfg.get("input_tokens")} input / {cfg.get("output_tokens")} output tokens, unique prompts, '
            f'ignore_eos. Concurrency is total across instances ({cfg.get("nodes_per_instance")} nodes per '
            'instance); each row shows the concurrency with the highest mean.',
            'Variation = (max - min) / mean across repeats, as measured. '
            'Scaling efficiency = mean / (nodes / base nodes x base mean). '
            'Steady window = from the first refill to the last moment all workers were busy.',
        ]
        with open(os.path.join(out_dir, f'table2_{label}.md'), 'w') as fh:
            fh.write('\n'.join(lines) + '\n')
        print('\n'.join(lines))
        print()

    if args.environment:
        with open(os.path.join(out_dir, 'table1.md'), 'w') as fh:
            fh.write(render_table1(args.environment))

    print(f'Wrote {out_dir}')


if __name__ == '__main__':
    main()
