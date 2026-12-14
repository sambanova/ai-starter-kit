"""Can the client keep up at full-campaign concurrency? Runs one point against the fake endpoint.

Default: 384 concurrent requests (16 Qwen instances x 24) with 16,000-token prompts, 2 requests
per worker, 1 repeat. Checks that every request completes with the right token counts and prints
how long the client took and its peak memory. No cluster needed.

    python tests/smoke_concurrency.py [--concurrency 384] [--input-tokens 16000] [--workers 8]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import resource
import shutil
import socket
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)
sys.path.insert(0, HERE)

from fake_endpoint import make_server, serve_in_background  # noqa: E402
from make_dataset import PromptBuilder, load_tokenizer  # noqa: E402

TOKENIZER = 'Qwen/Qwen3-235B-A22B-Instruct-2507'


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--concurrency', type=int, default=384)
    p.add_argument('--input-tokens', type=int, default=16000)
    p.add_argument('--output-tokens', type=int, default=512)
    p.add_argument('--requests-per-worker', type=int, default=2)
    p.add_argument('--workers', type=int, default=8, help='Processes building prompts')
    a = p.parse_args()

    tmp = tempfile.mkdtemp(prefix='sn50_smoke_')
    cfg = os.path.join(tmp, 'cfg.yaml')
    with open(cfg, 'w') as fh:
        fh.write(
            f"""label: smoke
model_name: Qwen3-235B-A22B-Instruct-2507
tokenizer: {TOKENIZER}
count_mode: chat
input_tokens: {a.input_tokens}
output_tokens: {a.output_tokens}
nodes_per_instance: 2
base_nodes: 2
target_tokens_per_s: null
concurrency_per_instance: 24
requests_per_worker: {a.requests_per_worker}
warmup_requests_per_worker: 0
repeats: 1
cooldown_s: 0
timeout_s: 1800
sampling_params: {{ignore_eos: true}}
results_root: {tmp}
"""
        )
    builder = PromptBuilder(load_tokenizer(TOKENIZER), 'chat')
    s = socket.socket()
    s.bind(('127.0.0.1', 0))
    port = s.getsockname()[1]
    s.close()
    env = dict(os.environ, SAMBANOVA_API_BASE=f'http://127.0.0.1:{port}/v1', SAMBANOVA_API_KEY='test')
    ds = os.path.join(tmp, 'ds')
    nodes = 2 * (a.concurrency // 24 or 1)
    base = [sys.executable, os.path.join(PKG, 'run_point.py'), '--config', cfg, '--nodes', str(nodes),
            '--concurrency', str(a.concurrency), '--workers', str(a.workers)]  # fmt: skip
    t0 = time.time()
    subprocess.run(base + ['--prepare-datasets', ds], env=env, cwd=PKG, check=True, capture_output=True)
    t_build = time.time() - t0

    # Count every prompt before the server starts: counting a 16K prompt takes ~30 ms of GIL inside
    # the request, and at 384 simultaneous requests the fake server would then fall behind on
    # accepting connections (macOS caps the backlog at 128) and fail requests the client sent fine.
    counts = {}
    for name in os.listdir(ds):
        if name.endswith('.jsonl'):
            with open(os.path.join(ds, name)) as fh:
                for line in fh:
                    text = json.loads(line)['prompt']
                    counts[text] = builder.count(text)

    def count(text: str) -> int:
        return counts[text] if text in counts else builder.count(text)

    # Every request gets a slot at once (batch = concurrency); prefill and decode are fast, so the
    # time measured is mostly the client's own overhead.
    server = make_server(port, count, batch=a.concurrency, prefill_tok_per_s=2e6, decode_tok_per_s=5000)
    serve_in_background(server)

    t0 = time.time()
    res = subprocess.run(
        base + ['--datasets', ds, '--results-dir', os.path.join(tmp, 'pt')],
        env=env,
        cwd=PKG,
        capture_output=True,
        text=True,
    )
    t_run = time.time() - t0
    server.shutdown()
    server.server_close()
    if res.returncode != 0:
        print(res.stdout[-3000:], res.stderr[-3000:])
        raise SystemExit('run_point.py failed')

    rep = os.path.join(tmp, 'rep')
    agg = [sys.executable, os.path.join(PKG, 'aggregate.py'), os.path.join(tmp, 'pt'), '--out', rep]
    subprocess.run(agg, cwd=PKG, check=True, capture_output=True)
    with open(os.path.join(tmp, 'rep', 'requests.csv')) as fh:
        reqs = list(csv.DictReader(fh))
    ok = [r for r in reqs if r['ok'] == 'True']
    bad_in = [r for r in ok if float(r['input_tokens']) != a.input_tokens]
    bad_out = [r for r in ok if float(r['output_tokens']) != a.output_tokens]
    peak_mb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / (
        1024 * 1024 if sys.platform == 'darwin' else 1024
    )
    print(f'concurrency {a.concurrency}, {len(reqs)} requests of {a.input_tokens} in / {a.output_tokens} out')
    print(f'datasets: {t_build:.0f}s with {a.workers} workers; run: {t_run:.0f}s; peak child memory ~{peak_mb:.0f} MB')
    print(f'ok {len(ok)}/{len(reqs)}, input off {len(bad_in)}, output off {len(bad_out)}')
    if len(ok) != len(reqs):
        from collections import Counter

        errs = Counter((r['error_code'], r['error_msg'][:120]) for r in reqs if r['ok'] != 'True')
        for (code, msg), n in errs.most_common(5):
            print(f'  {n} x error {code}: {msg}')
    assert len(ok) == len(reqs) == a.concurrency * a.requests_per_worker, 'every request should complete'
    assert not bad_in and not bad_out
    print('OK: the client kept up')
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
