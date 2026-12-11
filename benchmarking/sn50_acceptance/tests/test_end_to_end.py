"""End-to-end check of the harness against a fake endpoint: make_dataset -> run_point (Kit) -> aggregate.

No cluster or API key needed; it downloads the Qwen3 tokenizer from HuggingFace the first time.

    python tests/test_end_to_end.py

It runs two node counts (2 and 4 nodes, the second with two instances' worth of concurrency) with
3 repeats each, injects one failure and one short reply into a third point, and checks that the
tables come out with the right shape, numbers and flags.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)
sys.path.insert(0, HERE)

from fake_endpoint import make_server, serve_in_background  # noqa: E402
from make_dataset import PromptBuilder, load_tokenizer  # noqa: E402

TOKENIZER = 'Qwen/Qwen3-235B-A22B-Instruct-2507'


def free_port() -> int:
    s = socket.socket()
    s.bind(('127.0.0.1', 0))
    port: int = s.getsockname()[1]
    s.close()
    return port


def write_config(tmp: str, results_root: str) -> str:
    path = os.path.join(tmp, 'test_config.yaml')
    with open(path, 'w') as fh:
        fh.write(
            f"""label: fake-qwen
model_name: Qwen3-235B-A22B-Instruct-2507
tokenizer: {TOKENIZER}
count_mode: chat
input_tokens: 1000
output_tokens: 64
nodes_per_instance: 2
base_nodes: 2
target_tokens_per_s: 10000
concurrency_per_instance: 4
requests_per_worker: 6
warmup_requests_per_worker: 1
repeats: 3
cooldown_s: 0
timeout_s: 300
sampling_params: {{}}
results_root: {results_root}
"""
        )
    return path


def run_point(config: str, nodes: int, port: int, extra: list[str] | None = None) -> None:
    env = dict(os.environ, SAMBANOVA_API_BASE=f'http://127.0.0.1:{port}/v1', SAMBANOVA_API_KEY='test')
    cmd = [sys.executable, os.path.join(PKG, 'run_point.py'), '--config', config, '--nodes', str(nodes), *(extra or [])]
    res = subprocess.run(cmd, env=env, cwd=PKG, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout[-3000:], res.stderr[-3000:])
        raise SystemExit(f'run_point.py failed for {nodes} nodes')


def check_config_override(tmp: str, label_dir: str, rows: dict[int, dict[str, str]]) -> None:
    """--config replaces only the target; a label with no measured point stops with an error."""
    override = os.path.join(tmp, 'override.local.yaml')
    with open(override, 'w') as fh:
        fh.write('label: fake-qwen\ntarget_tokens_per_s: 12345\n')
    out = os.path.join(tmp, 'report_override')
    subprocess.run(
        [sys.executable, os.path.join(PKG, 'aggregate.py'), label_dir, '--config', override, '--out', out],
        check=True,
        cwd=PKG,
        capture_output=True,
    )
    with open(os.path.join(out, 'table2_fake-qwen.csv')) as fh:
        new = {int(r['nodes']): r for r in csv.DictReader(fh)}
    for n, base in rows.items():
        assert float(new[n]['target']) == 12345 * n / 2, f'target at {n} nodes: {new[n]["target"]}'
        same = {k: v for k, v in base.items() if k != 'target'}
        changed = {k: v for k, v in new[n].items() if k != 'target'}
        assert same == changed, f'--config changed more than the target at {n} nodes'

    wrong = os.path.join(tmp, 'wrong.local.yaml')
    with open(wrong, 'w') as fh:
        fh.write('label: not-measured\ntarget_tokens_per_s: 1\n')
    res = subprocess.run(
        [sys.executable, os.path.join(PKG, 'aggregate.py'), label_dir, '--config', wrong, '--out', out],
        cwd=PKG,
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0 and 'matches no measured point' in res.stderr, (res.returncode, res.stderr)


def main() -> None:
    tmp = tempfile.mkdtemp(prefix='sn50_e2e_')
    results_root = os.path.join(tmp, 'results')
    config = write_config(tmp, results_root)
    builder = PromptBuilder(load_tokenizer(TOKENIZER), 'chat')

    # Clean endpoint: batch 4 per "instance"; the 4-node point gets batch 8 (two instances).
    port = free_port()
    server = make_server(port, builder.count, batch=4)
    serve_in_background(server)
    run_point(config, 2, port)
    server.shutdown()
    server.server_close()

    port = free_port()
    server = make_server(port, builder.count, batch=8)
    serve_in_background(server)
    run_point(config, 4, port)
    server.shutdown()
    server.server_close()

    # Faulty endpoint for a 6-node point: every 10th request fails, every 7th stops short.
    port = free_port()
    server = make_server(port, builder.count, batch=12, fail_every=10, stop_early_every=7)
    serve_in_background(server)
    run_point(config, 6, port, ['--repeats', '1'])
    server.shutdown()
    server.server_close()

    label_dir = os.path.join(results_root, 'fake-qwen')
    subprocess.run(
        [
            sys.executable,
            os.path.join(PKG, 'aggregate.py'),
            label_dir,
            '--environment',
            os.path.join(PKG, 'environment.yaml'),
        ],
        check=True,
        cwd=PKG,
    )

    report = os.path.join(label_dir, 'report')
    with open(os.path.join(report, 'table2_fake-qwen.csv')) as fh:
        rows = {int(r['nodes']): r for r in csv.DictReader(fh)}
    with open(os.path.join(report, 'requests.csv')) as fh:
        reqs = list(csv.DictReader(fh))

    assert sorted(rows) == [2, 4, 6], rows.keys()
    assert rows[2]['concurrency'] == '4' and rows[4]['concurrency'] == '8', 'concurrency should scale with instances'
    assert rows[2]['repeats'] == '3' and rows[4]['repeats'] == '3'
    for n in (2, 4):
        assert rows[n]['flags'] == '', (
            f'clean point {n} has flags: {rows[n]["flags"]}'
        )
    eff = float(rows[4]['scaling_efficiency'])
    assert 0.8 < eff < 1.2, f'4-node efficiency should be near 100% with twice the capacity, got {eff:.2%}'
    assert 'errors' in rows[6]['flags'] and 'outputs not 64 tokens' in rows[6]['flags'], rows[6]['flags']
    measured = [r for r in reqs if r['ok'] == 'True']
    assert all(float(r['input_tokens']) == 1000 for r in measured), 'server-side input tokens should equal the target'
    assert len({r['point_dir'] for r in reqs}) == 3
    assert os.path.exists(os.path.join(report, 'table1.md'))
    with open(os.path.join(label_dir, os.listdir(label_dir)[0], 'manifest.json')) as fh:
        assert json.load(fh)['plan']['label'] == 'fake-qwen'

    check_config_override(tmp, label_dir, rows)

    print(f'\nOK: end-to-end harness test passed ({tmp})')
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
