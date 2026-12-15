"""End-to-end check of run_campaign.py with a fake kubectl and a fake endpoint. No cluster needed.

    python tests/test_campaign.py

Covers: the preflight refusing to start while another deployment serves the same model; a
two-point campaign in kubectl mode (racks drawn from the seed, nodes labelled and unlabelled,
deployment applied and deleted, placement recorded, datasets deleted, report with both rows);
resume doing nothing once every point is done; and run_point.py refusing to measure when the
deployment has more rank pods than --nodes or runs with a forbidden environment variable; the
acceptance-rate probe and the full nodeSelector on the group.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import socket
import stat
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
MODEL = 'Qwen3-235B-A22B-Instruct-2507'


def free_port() -> int:
    s = socket.socket()
    s.bind(('127.0.0.1', 0))
    port: int = s.getsockname()[1]
    s.close()
    return port


def write(path: str, text: str) -> str:
    with open(path, 'w') as fh:
        fh.write(text)
    return path


def main() -> None:
    tmp = tempfile.mkdtemp(prefix='sn50_campaign_')
    bindir = os.path.join(tmp, 'bin')
    os.makedirs(bindir)
    kubectl = write(
        os.path.join(bindir, 'kubectl'),
        f'#!/bin/sh\nexec "{sys.executable}" "{os.path.join(HERE, "fake_kubectl.py")}" "$@"\n',
    )
    os.chmod(kubectl, os.stat(kubectl).st_mode | stat.S_IEXEC)

    state_path = os.path.join(tmp, 'kube.json')
    nodes = {f'n{i}': {'acpHost': f'h{i}', 'arch': 'sn50'} for i in range(1, 7)}
    other = {'sambastack/qwen-helm': {'spec': {'groups': [{'minReplicas': 1}]}, '_servingNames': [MODEL]}}
    with open(state_path, 'w') as fh:
        json.dump({'nodes': nodes, 'nodes_per_instance': 2, 'modeldeployments': other, 'serving_names': [MODEL]}, fh)

    config = write(
        os.path.join(tmp, 'cfg.yaml'),
        f"""label: fake-qwen
model_name: {MODEL}
tokenizer: {TOKENIZER}
count_mode: chat
input_tokens: 300
output_tokens: 16
nodes_per_instance: 2
base_nodes: 2
target_tokens_per_s: 1000
concurrency_per_instance: 2
requests_per_worker: 3
warmup_requests_per_worker: 1
repeats: 2
cooldown_s: 0
timeout_s: 120
sampling_params: {{ignore_eos: true}}
acceptance_probe_requests_per_worker: 1
results_root: {os.path.join(tmp, 'results')}
""",
    )
    plan = write(
        os.path.join(tmp, 'plan.yaml'),
        f"""name: test-campaign
config: {config}
campaigns_root: {os.path.join(tmp, 'campaigns')}
seed: 7
nodes_per_rack: 2
rack_counts: [1, 2]
dataset_workers: 1
racks_by: host
racks:
  rackA: [h1, h2]
  rackB: [h3, h4]
  rackC: [h5, h6]
deploy:
  mode: kubectl
  name: qwen-acc
  namespace: sambastack
  poll_s: 0.2
  ready_timeout_s: 20
  teardown_timeout_s: 20
  forbidden_env: [PROFILE_ON]
  template:
    bundle: fake-bundle
    groups: [{{name: default, qosList: [free]}}]
    nodeSelector: {{arch: sn50}}
""",
    )

    builder = PromptBuilder(load_tokenizer(TOKENIZER), 'chat')
    port = free_port()
    server = make_server(port, builder.count, batch=8, prefill_tok_per_s=1e6, decode_tok_per_s=4000)
    serve_in_background(server)
    env = dict(
        os.environ,
        PATH=f'{bindir}{os.pathsep}{os.environ["PATH"]}',
        FAKE_KUBE_STATE=state_path,
        SAMBANOVA_API_BASE=f'http://127.0.0.1:{port}/v1',
        SAMBANOVA_API_KEY='test',
    )

    def campaign(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, os.path.join(PKG, 'run_campaign.py'), *args],
            env=env,
            cwd=PKG,
            capture_output=True,
            text=True,
        )

    # 1. Another deployment serves the model: refuse to start.
    res = campaign('run', plan)
    assert res.returncode != 0 and 'Other deployments also serve' in res.stderr, (res.returncode, res.stderr[-2000:])
    with open(state_path) as fh:
        st = json.load(fh)
    st['modeldeployments'] = {}
    with open(state_path, 'w') as fh:
        json.dump(st, fh)

    # 2. The plan prints the same draw the run will use.
    res = campaign('plan', plan)
    assert res.returncode == 0 and 'r02' in res.stdout, res.stderr[-2000:]

    # 3. Full campaign.
    res = campaign('run', plan)
    if res.returncode != 0:
        print(res.stdout[-4000:], res.stderr[-4000:])
        raise SystemExit('run_campaign.py run failed')
    cdir = os.path.join(tmp, 'campaigns', 'test-campaign')
    with open(os.path.join(cdir, 'state.json')) as fh:
        state = json.load(fh)['points']
    for pid in ('r01', 'r02'):
        assert state[pid]['status'] == 'done', (
            pid,
            state[pid].get('error'),
            open(os.path.join(cdir, 'campaign.log')).read(),
        )
        assert set(state[pid]['placement']['nodes']) <= set(state[pid]['drawn_nodes']), state[pid]['placement']
        assert len(state[pid]['placement']['nodes']) == state[pid]['nodes']
        assert all(n.startswith('n') for n in state[pid]['drawn_nodes']), 'hosts should be resolved to node names'
        assert not os.path.exists(os.path.join(cdir, 'datasets', pid)), f'{pid} datasets should be deleted'
        assert os.path.exists(os.path.join(cdir, 'points', pid, 'env', 'nodes.txt'))
        with open(os.path.join(cdir, 'points', pid, 'run_point.log')) as fh:
            log = fh.read()
        assert log.count('prompts ready (reused)') == 2, f'{pid} should reuse the datasets built in the background'
        assert 'Placement OK' in log, log[-1500:]
        assert 'Environment OK' in log, log[-1500:]
        point_dirs = [d for d in os.listdir(os.path.join(cdir, 'points', pid)) if d[:2] == '20']
        with open(os.path.join(cdir, 'points', pid, point_dirs[0], 'manifest.json')) as fh:
            manifest = json.load(fh)
        assert manifest['forbidden_env_checked'] == ['PROFILE_ON'], manifest['forbidden_env_checked']
        probe = manifest['acceptance_probe']
        assert probe.get('acceptance_rate_mean') == 0.7 and probe['requests_with_rate'] == probe['requests'], probe
    with open(state_path) as fh:
        st = json.load(fh)
    assert not st['modeldeployments'], 'deployment should be deleted after the last point'
    assert all('sn50-acceptance/pool' not in labels for labels in st['nodes'].values()), 'pool labels should be removed'
    applies = [c for c in st['calls'] if c.startswith('apply')]
    assert len(applies) == 2, st['calls']
    for spec, pid in zip(st['applied'], ('r01', 'r02')):
        want = {'arch': 'sn50', 'sn50-acceptance/pool': pid}
        assert spec['groups'][0]['nodeSelector'] == want, spec['groups'][0]  # full selector on the group
    with open(os.path.join(cdir, 'report', 'runs.csv')) as fh:
        sources = {r['acceptance_rate_source'] for r in csv.DictReader(fh)}
    assert sources == {'probe'}, sources  # throughput runs carry no rate; it comes from the probe
    with open(os.path.join(cdir, 'report', 'table2_fake-qwen.csv')) as fh:
        rows = {int(r['nodes']): r for r in csv.DictReader(fh)}
    assert sorted(rows) == [2, 4], rows.keys()
    assert rows[4]['concurrency'] == '4' and rows[2]['repeats'] == '2', rows
    assert 'r01' in res.stdout and 'done' in res.stdout, 'run should end with the status table'

    # 4. Resume: nothing left to do.
    res = campaign('run', plan)
    assert res.returncode == 0 and 'Nothing to run' in res.stdout, res.stdout[-2000:]

    # 5. run_point.py refuses to measure on more pods than --nodes.
    st['modeldeployments'] = {'sambastack/qwen-x': {'spec': {'groups': [{'minReplicas': 1}]}}}
    st['extra_pods'] = 1
    with open(state_path, 'w') as fh:
        json.dump(st, fh)
    res = subprocess.run(
        [sys.executable, os.path.join(PKG, 'run_point.py'), '--config', config, '--nodes', '2',
         '--deployment', 'qwen-x', '--results-dir', os.path.join(tmp, 'guard')],
        env=env, cwd=PKG, capture_output=True, text=True,
    )  # fmt: skip
    assert res.returncode != 0 and '3 ready rank pods, expected 2' in res.stderr, (res.returncode, res.stderr[-1500:])

    # 6. ... and when a forbidden variable (profiling) is set in the pods.
    st['extra_pods'] = 0
    st['pod_env'] = {'PROFILE_ON': '1'}
    with open(state_path, 'w') as fh:
        json.dump(st, fh)
    res = subprocess.run(
        [sys.executable, os.path.join(PKG, 'run_point.py'), '--config', config, '--nodes', '2',
         '--deployment', 'qwen-x', '--forbidden-env', 'PROFILE_ON', '--results-dir', os.path.join(tmp, 'guard2')],
        env=env, cwd=PKG, capture_output=True, text=True,
    )  # fmt: skip
    assert res.returncode != 0 and 'Environment check failed' in res.stderr, (res.returncode, res.stderr[-1500:])
    assert 'PROFILE_ON' in res.stderr, res.stderr[-1500:]

    server.shutdown()
    server.server_close()
    print(f'\nOK: campaign test passed ({tmp})')
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
