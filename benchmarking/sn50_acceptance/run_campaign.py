"""Runs a whole scaling campaign (every rack count of one model) unattended, from a plan YAML.

For each point (a number of racks) it draws the racks at random from the inventory with the plan's
seed, deploys that many instances on them, waits until they serve, checks that exactly the expected
rank pods run on the drawn nodes, snapshots the cluster, runs run_point.py, refreshes the campaign
report, and tears the deployment down. Progress lives in <campaign>/state.json: a failed point is
recorded and the campaign moves on; `run` again (or --retry-failed) picks up where it stopped.

    python run_campaign.py inventory                         # nodes, hosts, labels: to fill the plan
    python run_campaign.py plan   campaigns/<name>.local.yaml # what would run, racks drawn; touches nothing
    python run_campaign.py prepare campaigns/<name>.local.yaml --only 1,2   # build datasets ahead
    python run_campaign.py run    campaigns/<name>.local.yaml [--only 1,2] [--retry-failed]
    python run_campaign.py status campaigns/<name>.local.yaml # morning summary

Deploy modes (plan: deploy.mode):
  manual   the script pauses at each point, says what to deploy (instances, nodes), waits for Enter,
           then checks the placement itself. Needs someone at the terminal; works whatever the
           supported deploy path turns out to be.
  kubectl  applies a ModelDeployment (spec from the plan, groups[].minReplicas = instances) with a
           nodeSelector on a temporary node label set on the drawn racks, and deletes it afterwards.
           Assumes minReplicas gives exactly that many instances (to be confirmed with the platform team); the
           placement check before and after each point catches it if not.
  helm     not implemented until we know the values layout.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import random
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

import yaml

import cluster

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


# ---------- plan ----------


def load_plan(path: str) -> Dict[str, Any]:
    with open(path) as fh:
        plan: Dict[str, Any] = yaml.safe_load(fh)
    plan['_path'] = os.path.abspath(path)
    base = os.path.dirname(plan['_path'])
    cfg_path = plan['config'] if os.path.isabs(plan['config']) else os.path.join(base, plan['config'])
    if not os.path.exists(cfg_path):
        cfg_path = os.path.join(HERE, plan['config'])
    plan['_config_path'] = os.path.abspath(cfg_path)
    with open(plan['_config_path']) as fh:
        plan['_cfg'] = yaml.safe_load(fh)
    root = plan.get('campaigns_root') or os.path.join(
        os.path.normpath(os.path.join(HERE, plan['_cfg']['results_root'])), 'campaigns'
    )
    plan['_dir'] = os.path.join(root, plan['name'])
    plan.setdefault('nodes_per_rack', 2)
    plan.setdefault('deploy', {})
    plan['deploy'].setdefault('mode', 'manual')
    plan['deploy'].setdefault('namespace', 'sambastack')
    plan['deploy'].setdefault('pin', 'label')
    plan['deploy'].setdefault('pool_label', 'sn50-acceptance/pool')
    plan['deploy'].setdefault('ready_timeout_s', 1800)
    plan['deploy'].setdefault('teardown_timeout_s', 600)
    # False: only check the node count and record which nodes served (when pinning to the drawn
    # racks is not possible); the racks actually used are then in state.json, not the drawn ones.
    plan['deploy'].setdefault('enforce_drawn_nodes', True)
    return plan


def inventory(
    plan: Dict[str, Any], live_nodes: Optional[List[Dict[str, Any]]] = None, resolve: bool = False
) -> Dict[str, List[str]]:
    """rack -> node names, from the plan's `racks` list, or grouped by the node label `rack_label`.

    With `racks_by: host` the list holds host names (as in the datacenter inventory); `resolve`
    turns them into node names through the nodes' host label, which needs the cluster. The draw
    only depends on the rack names, so the unresolved list gives the same plan."""
    if plan.get('racks'):
        racks = {str(k): [str(x) for x in v] for k, v in plan['racks'].items()}
        if plan.get('racks_by', 'node') == 'host' and resolve:
            by_host = {n['host']: n['name'] for n in (live_nodes if live_nodes is not None else cluster.nodes())}
            missing = sorted(h for members in racks.values() for h in members if h not in by_host)
            if missing:
                raise SystemExit(f'Hosts in the plan that no node of this cluster carries: {", ".join(missing)}')
            racks = {r: [by_host[h] for h in members] for r, members in racks.items()}
        return racks
    key = plan.get('rack_label')
    if not key:
        raise SystemExit('The plan needs either `racks` (rack -> node names) or `rack_label`.')
    racks: Dict[str, List[str]] = {}
    for n in live_nodes if live_nodes is not None else cluster.nodes():
        rack = n['labels'].get(key)
        if rack and rack != 'unknown':
            racks.setdefault(rack, []).append(n['name'])
    if not racks:
        raise SystemExit(f'No node carries a usable `{key}` label; list the racks in the plan instead.')
    return racks


def build_points(plan: Dict[str, Any], racks: Dict[str, List[str]]) -> List[Dict[str, Any]]:
    cfg = plan['_cfg']
    npr, npi = plan['nodes_per_rack'], cfg['nodes_per_instance']
    for rack, members in racks.items():
        if len(members) != npr:
            raise SystemExit(f'Rack {rack} lists {len(members)} nodes, the plan says {npr} per rack')
    names = sorted(racks)
    points = []
    for k in plan['rack_counts']:
        if k > len(names):
            raise SystemExit(f'Point of {k} racks, but the inventory has {len(names)}')
        nodes = k * npr
        if nodes % npi:
            raise SystemExit(f'{k} racks = {nodes} nodes, not a multiple of {npi} nodes per instance')
        instances = nodes // npi
        # Independent draw per point (not nested), reproducible from the seed.
        drawn = sorted(random.Random(f'{plan["seed"]}:{plan["name"]}:{k}').sample(names, k))
        cpi = plan.get('concurrency_per_instance') or cfg['concurrency_per_instance']
        points.append(
            {
                'id': f'r{k:02d}',
                'racks': k,
                'nodes': nodes,
                'instances': instances,
                'concurrency': cpi * instances,
                'drawn_racks': drawn,
                'drawn_nodes': sorted(n for r in drawn for n in racks[r]),
            }
        )
    return points


# ---------- state ----------


class State:
    def __init__(self, plan: Dict[str, Any]) -> None:
        self.path = os.path.join(plan['_dir'], 'state.json')
        self.log_path = os.path.join(plan['_dir'], 'campaign.log')
        self.data: Dict[str, Any] = {'points': {}}
        if os.path.exists(self.path):
            with open(self.path) as fh:
                self.data = json.load(fh)

    def point(self, pid: str) -> Dict[str, Any]:
        return dict(self.data['points'].get(pid, {'status': 'pending'}))

    def update(self, pid: str, **fields: Any) -> None:
        self.data['points'].setdefault(pid, {'status': 'pending'}).update(fields)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + '.tmp'
        with open(tmp, 'w') as fh:
            json.dump(self.data, fh, indent=2)
        os.replace(tmp, self.path)

    def log(self, msg: str) -> None:
        line = f'{dt.datetime.now().isoformat(timespec="seconds")} {msg}'
        print(line, flush=True)
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        with open(self.log_path, 'a') as fh:
            fh.write(line + '\n')


# ---------- deployers ----------


class Deployer:
    def __init__(self, plan: Dict[str, Any], state: State) -> None:
        self.plan, self.state = plan, state
        self.d = plan['deploy']
        self.ns = self.d['namespace']
        self.name = self.d['name']

    def deploy(self, point: Dict[str, Any]) -> None:
        raise NotImplementedError

    def wait_ready(self, point: Dict[str, Any]) -> None:
        def ready() -> bool:
            md = cluster.model_deployment(self.name, self.ns)
            if not md or not cluster.deployment_ready(md, point['instances']):
                return False
            pl = cluster.placement(self.name, self.ns)
            return bool(pl['ready_pods'] == point['nodes'] and pl['not_ready_pods'] == 0)

        cluster.wait_for(
            ready,
            self.d['ready_timeout_s'],
            interval_s=float(self.d.get('poll_s', 15)),
            what=f'{point["instances"]} instance(s) serving',
        )

    def teardown(self, point: Dict[str, Any]) -> None:
        pass


class ManualDeployer(Deployer):
    def deploy(self, point: Dict[str, Any]) -> None:
        if not sys.stdin.isatty() and not os.environ.get('SN50_MANUAL_AUTOCONFIRM'):
            raise RuntimeError('manual mode needs a terminal to confirm each point')
        print(
            f'\n=== Point {point["id"]}: deploy now ===\n'
            f'  ModelDeployment {self.ns}/{self.name}: {point["instances"]} instance(s)\n'
            f'  on exactly these nodes ({point["racks"]} racks: {", ".join(point["drawn_racks"])}):\n'
            f'    {", ".join(point["drawn_nodes"])}\n'
            f'  Press Enter when it is deployed (the script then waits for Serving and checks the pods).',
            flush=True,
        )
        if not os.environ.get('SN50_MANUAL_AUTOCONFIRM'):
            input()


class KubectlDeployer(Deployer):
    def manifest(self, point: Dict[str, Any]) -> Dict[str, Any]:
        spec = json.loads(json.dumps(self.d['template']))  # deep copy
        for g in spec.get('groups') or [{'name': 'default'}]:
            g['minReplicas'] = point['instances']
        spec.setdefault('groups', [{'name': 'default', 'minReplicas': point['instances']}])
        # A group's nodeSelector replaces the operator's default one, so each group gets the full
        # selector: the template's (which must carry the cluster's arch label), its own, the pool.
        base = spec.get('nodeSelector') or {}
        for g in spec['groups']:
            if self.d['pin'] == 'label':
                g['nodeSelector'] = {**base, **(g.get('nodeSelector') or {}), self.d['pool_label']: point['id']}
        return {
            'apiVersion': 'sambanova.ai/v1alpha1',
            'kind': 'ModelDeployment',
            'metadata': {
                'name': self.name,
                'namespace': self.ns,
                'labels': {'app.kubernetes.io/part-of': 'sn50-acceptance'},
            },
            'spec': spec,
        }

    def deploy(self, point: Dict[str, Any]) -> None:
        if cluster.model_deployment(self.name, self.ns):
            raise RuntimeError(f'{self.ns}/{self.name} already exists; delete it or run teardown first')
        if self.d['pin'] == 'label':
            cluster.label_nodes(point['drawn_nodes'], self.d['pool_label'], point['id'])
        cluster.kubectl('apply', '-f', '-', input_text=json.dumps(self.manifest(point)))

    def teardown(self, point: Dict[str, Any]) -> None:
        try:
            if cluster.model_deployment(self.name, self.ns):
                cluster.kubectl('delete', 'modeldeployment', self.name, '-n', self.ns, '--wait=false')
            cluster.wait_for(
                lambda: not cluster.rank_pods(self.name, self.ns),
                self.d['teardown_timeout_s'],
                interval_s=float(self.d.get('poll_s', 15)),
                what='pods gone',
            )
        finally:
            if self.d['pin'] == 'label':
                cluster.label_nodes(point['drawn_nodes'], self.d['pool_label'], None)


def make_deployer(plan: Dict[str, Any], state: State) -> Deployer:
    mode = plan['deploy']['mode']
    if mode == 'manual':
        return ManualDeployer(plan, state)
    if mode == 'kubectl':
        if 'template' not in plan['deploy']:
            raise SystemExit('deploy.mode kubectl needs deploy.template (the ModelDeployment spec)')
        return KubectlDeployer(plan, state)
    if mode == 'helm':
        raise SystemExit('deploy.mode helm is not implemented yet (waiting on how the values are laid out)')
    raise SystemExit(f'Unknown deploy.mode {mode!r}')


# ---------- steps ----------


def run_point_cmd(plan: Dict[str, Any], point: Dict[str, Any]) -> List[str]:
    cmd = [
        PY, os.path.join(HERE, 'run_point.py'),
        '--config', plan['_config_path'],
        '--nodes', str(point['nodes']),
        '--concurrency', str(point['concurrency']),
        '--tag', f'{plan["name"]}-{point["id"]}',
        '--datasets', os.path.join(plan['_dir'], 'datasets', point['id']),
        '--workers', str(plan.get('dataset_workers', 4)),
    ]  # fmt: skip
    if plan.get('repeats'):
        cmd += ['--repeats', str(plan['repeats'])]
    if plan.get('requests_per_worker'):
        cmd += ['--requests-per-worker', str(plan['requests_per_worker'])]
    return cmd


def prepare_cmd(plan: Dict[str, Any], point: Dict[str, Any]) -> List[str]:
    cmd = run_point_cmd(plan, point)
    i = cmd.index('--datasets')
    return cmd[:i] + ['--prepare-datasets', cmd[i + 1]] + cmd[i + 2 :]


def preflight(plan: Dict[str, Any], args: argparse.Namespace) -> None:
    if not os.environ.get('SAMBANOVA_API_KEY'):
        raise SystemExit('SAMBANOVA_API_KEY is not set')
    if not os.environ.get('SAMBANOVA_API_BASE'):
        raise SystemExit('SAMBANOVA_API_BASE is not set (use the api- host)')
    model = plan['_cfg']['model_name']
    others = [
        f'{md["metadata"].get("namespace")}/{md["metadata"]["name"]}'
        for md in cluster.model_deployments()
        if model in ((md.get('status') or {}).get('servingNames') or [])
        and not (
            md['metadata']['name'] == plan['deploy']['name']
            and md['metadata'].get('namespace') == plan['deploy']['namespace']
        )
    ]
    if others and not args.allow_other_deployments:
        raise SystemExit(
            f'Other deployments also serve {model}: {", ".join(others)}. The gateway could send them part of '
            'the load. Remove them, or pass --allow-other-deployments if you are sure they get no traffic.'
        )


def refresh_report(plan: Dict[str, Any]) -> None:
    points_dir = os.path.join(plan['_dir'], 'points')
    if not os.path.isdir(points_dir):
        return
    cmd = [PY, os.path.join(HERE, 'aggregate.py'), points_dir, '--out', os.path.join(plan['_dir'], 'report')]
    cmd += ['--config', plan['_config_path']]
    subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)


def run_one(plan: Dict[str, Any], state: State, deployer: Deployer, point: Dict[str, Any]) -> None:
    pid = point['id']
    pdir = os.path.join(plan['_dir'], 'points', pid)
    os.makedirs(pdir, exist_ok=True)
    state.update(pid, status='running', started_at=dt.datetime.now().isoformat(), error=None, **point)
    state.log(f'{pid}: deploying {point["instances"]} instance(s) on {", ".join(point["drawn_racks"])}')
    try:
        deployer.deploy(point)
        deployer.wait_ready(point)
        allowed = point['drawn_nodes'] if plan['deploy']['enforce_drawn_nodes'] else None
        pl = cluster.check_placement(deployer.name, deployer.ns, point['nodes'], allowed)
        state.update(pid, placement=pl)
        state.log(f'{pid}: serving on {", ".join(pl["hosts"]) or ", ".join(pl["nodes"])}')
        subprocess.run([os.path.join(HERE, 'capture_env.sh'), os.path.join(pdir, 'env')], capture_output=True)

        cmd = run_point_cmd(plan, point) + [
            '--results-dir', pdir,
            '--deployment', deployer.name,
            '--namespace', deployer.ns,
            '--delete-datasets',
            '--note', f'campaign {plan["name"]} {pid}: racks {",".join(point["drawn_racks"])}',
        ]  # fmt: skip
        if allowed:
            cmd += ['--allowed-nodes', ','.join(allowed)]
        if plan['deploy'].get('forbidden_env'):
            cmd += ['--forbidden-env', ','.join(plan['deploy']['forbidden_env'])]
        state.log(f'{pid}: measuring at concurrency {point["concurrency"]}')
        with open(os.path.join(pdir, 'run_point.log'), 'w') as log:
            res = subprocess.run(cmd, cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
        if res.returncode == 3:
            raise RuntimeError('placement changed during the run (see run_point.log)')
        if res.returncode != 0:
            raise RuntimeError(f'run_point.py exited {res.returncode} (see {pid}/run_point.log)')
        state.update(pid, status='done', finished_at=dt.datetime.now().isoformat())
        state.log(f'{pid}: done')
    except KeyboardInterrupt:
        state.update(pid, status='interrupted', finished_at=dt.datetime.now().isoformat())
        state.log(f'{pid}: interrupted')
        raise
    except Exception as e:  # record and move on
        state.update(pid, status='failed', error=str(e), finished_at=dt.datetime.now().isoformat())
        state.log(f'{pid}: FAILED: {e}')
    finally:
        try:
            deployer.teardown(point)
        except Exception as e:
            state.update(pid, teardown_error=str(e))
            state.log(f'{pid}: teardown problem: {e}')
        refresh_report(plan)


# ---------- commands ----------


def select(points: List[Dict[str, Any]], only: Optional[str]) -> List[Dict[str, Any]]:
    if not only:
        return points
    wanted = {int(x) for x in only.split(',') if x.strip()}
    return [p for p in points if p['racks'] in wanted]


def cmd_inventory(_: argparse.Namespace) -> None:
    # Every label except the generic Kubernetes ones, to spot which one names the rack.
    skip = ('kubernetes.io/', 'beta.kubernetes.io/', 'node.kubernetes.io/', 'vcluster')
    for n in cluster.nodes():
        labels = {k: v for k, v in n['labels'].items() if not k.startswith(skip)}
        print(f'{n["name"]}\thost={n["host"] or "?"}\t' + ' '.join(f'{k}={v}' for k, v in sorted(labels.items())))


def cmd_plan(args: argparse.Namespace) -> None:
    plan = load_plan(args.plan)
    points = select(build_points(plan, inventory(plan)), args.only)
    cfg = plan['_cfg']
    rpw = plan.get('requests_per_worker') or cfg['requests_per_worker']
    reps = plan.get('repeats') or cfg['repeats']
    print(f'Campaign {plan["name"]}: {cfg["label"]}, {cfg["input_tokens"]} in / {cfg["output_tokens"]} out, '
          f'deploy mode {plan["deploy"]["mode"]}, seed {plan["seed"]}')  # fmt: skip
    print(f'Folder: {plan["_dir"]}\n')
    print('point  racks  nodes  inst  conc  requests/repeat  racks drawn')
    for p in points:
        print(f'{p["id"]:<6} {p["racks"]:>5} {p["nodes"]:>6} {p["instances"]:>5} {p["concurrency"]:>5} '
              f'{p["concurrency"] * rpw:>16}  {", ".join(p["drawn_racks"])}')  # fmt: skip
    prompts = sum(p['concurrency'] * (rpw + cfg.get('warmup_requests_per_worker', 1)) * reps for p in points)
    print(f'\n{len(points)} points, {prompts:,} prompts to build in total.')


def cmd_prepare(args: argparse.Namespace) -> None:
    plan = load_plan(args.plan)
    for p in select(build_points(plan, inventory(plan)), args.only):
        print(f'{p["id"]}: building datasets', flush=True)
        subprocess.run(prepare_cmd(plan, p), cwd=HERE, check=True)


def cmd_run(args: argparse.Namespace) -> None:
    plan = load_plan(args.plan)
    os.makedirs(plan['_dir'], exist_ok=True)
    shutil.copy(plan['_path'], os.path.join(plan['_dir'], 'plan.yaml'))
    state = State(plan)
    points = select(build_points(plan, inventory(plan, resolve=True)), args.only)
    statuses = {p['id']: state.point(p['id'])['status'] for p in points}
    todo = [p for p in points if statuses[p['id']] != 'done' and (args.retry_failed or statuses[p['id']] != 'failed')]
    if not todo:
        print('Nothing to run: every selected point is done (or failed; use --retry-failed).')
        return
    preflight(plan, args)
    deployer = make_deployer(plan, state)
    state.log(f'campaign {plan["name"]}: {len(todo)} point(s) to run: {", ".join(p["id"] for p in todo)}')

    # Build the next point's datasets in the background while the current one runs.
    builder: Optional[subprocess.Popen[bytes]] = None
    builder_for: Optional[str] = None

    def start_build(p: Dict[str, Any]) -> None:
        nonlocal builder, builder_for
        logf = open(os.path.join(plan['_dir'], f'prepare_{p["id"]}.log'), 'w')
        builder = subprocess.Popen(prepare_cmd(plan, p), cwd=HERE, stdout=logf, stderr=subprocess.STDOUT)
        builder_for = p['id']

    start_build(todo[0])
    try:
        for i, p in enumerate(todo):
            if builder is not None and builder_for == p['id']:
                state.log(f'{p["id"]}: waiting for datasets')
                if builder.wait() != 0:
                    state.update(p['id'], status='failed', error='dataset build failed (see prepare log)')
                    state.log(f'{p["id"]}: FAILED: dataset build failed')
                    if i + 1 < len(todo):
                        start_build(todo[i + 1])
                    continue
            if i + 1 < len(todo):
                start_build(todo[i + 1])
            run_one(plan, state, deployer, p)
            if plan.get('pause_between_points_s'):
                time.sleep(plan['pause_between_points_s'])
    finally:
        if builder is not None and builder.poll() is None:
            builder.terminate()
    state.log(f'campaign {plan["name"]}: finished this pass')
    cmd_status(args)


def cmd_status(args: argparse.Namespace) -> None:
    plan = load_plan(args.plan)
    state = State(plan)
    refresh_report(plan)
    table = os.path.join(plan['_dir'], 'report', f'table2_{plan["_cfg"]["label"]}.csv')
    rows: Dict[int, Dict[str, str]] = {}
    if os.path.exists(table):
        with open(table) as fh:
            rows = {int(r['nodes']): r for r in csv.DictReader(fh)}
    npr = plan['nodes_per_rack']
    print(f'\nCampaign {plan["name"]} ({plan["_cfg"]["label"]}) - {plan["_dir"]}')
    print(
        f'{"point":<6} {"status":<12} {"conc":>5} {"mean":>9} {"target":>9} {"%":>6} {"scaling":>8} {"flags / error"}'
    )
    for p in build_points(plan, inventory(plan)):
        st = state.point(p['id'])
        r = rows.get(p['nodes'], {})
        mean = float(r['mean']) if r.get('mean') else None
        target = float(r['target']) if r.get('target') else None
        eff = r.get('scaling_efficiency')
        print(
            f'{p["id"]:<6} {st["status"]:<12} {p["concurrency"]:>5} '
            f'{f"{mean:,.0f}" if mean else "":>9} {f"{target:,.0f}" if target else "":>9} '
            f'{f"{mean / target:.0%}" if mean and target else "":>6} '
            f'{f"{float(eff):.0%}" if eff and eff != "N/A" else "":>8} '
            f'{st.get("error") or r.get("flags") or ""}'
        )
    print(f'(racks = nodes / {npr}; full tables in {os.path.join(plan["_dir"], "report")})')


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('inventory', help='List nodes, hosts and rack labels')
    for name in ('plan', 'prepare', 'run', 'status'):
        sp = sub.add_parser(name)
        sp.add_argument('plan')
        sp.add_argument('--only', help='Comma-separated rack counts, e.g. 1,2')
        if name == 'run':
            sp.add_argument('--retry-failed', action='store_true', help='Run failed points again')
            sp.add_argument('--allow-other-deployments', action='store_true')
    args = p.parse_args()
    {'inventory': cmd_inventory, 'plan': cmd_plan, 'prepare': cmd_prepare, 'run': cmd_run, 'status': cmd_status}[
        args.command
    ](args)


if __name__ == '__main__':
    main()
