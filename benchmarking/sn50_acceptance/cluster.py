"""kubectl helpers for the acceptance runs: which pods serve a ModelDeployment, on which nodes.

Everything goes through the `kubectl` on PATH (KUBECONFIG decides the cluster), so tests can put a
fake one first on PATH. Read-only except `apply`, `delete` and `label`, which only run_campaign.py
calls, and only in a deploy mode that the operator chose.
"""

from __future__ import annotations

import json
import subprocess
import time
from typing import Any, Dict, List, Optional


class KubectlError(RuntimeError):
    pass


def kubectl(*args: str, input_text: Optional[str] = None, timeout: int = 60) -> str:
    try:
        res = subprocess.run(
            ['kubectl', f'--request-timeout={timeout}s', *args],
            input=input_text,
            capture_output=True,
            text=True,
            timeout=timeout + 15,
        )
    except subprocess.TimeoutExpired as e:
        raise KubectlError(f'kubectl {" ".join(args)}: timed out') from e
    if res.returncode != 0:
        raise KubectlError(f'kubectl {" ".join(args)}: {res.stderr.strip() or res.stdout.strip()}')
    return res.stdout


def kubectl_json(*args: str) -> Any:
    return json.loads(kubectl(*args, '-o', 'json'))


# ---------- nodes ----------


def nodes() -> List[Dict[str, Any]]:
    """name, labels and host (the acpHost label) of every node."""
    out = []
    for n in kubectl_json('get', 'nodes')['items']:
        labels = n['metadata'].get('labels', {})
        out.append({'name': n['metadata']['name'], 'host': labels.get('acpHost', ''), 'labels': labels})
    return out


def label_nodes(names: List[str], key: str, value: Optional[str]) -> None:
    """Sets key=value on the nodes, or removes the key when value is None."""
    if not names:
        return
    arg = f'{key}-' if value is None else f'{key}={value}'
    kubectl('label', 'nodes', *names, arg, '--overwrite')


# ---------- ModelDeployments and their pods ----------


def model_deployments() -> List[Dict[str, Any]]:
    return list(kubectl_json('get', 'modeldeployments', '-A')['items'])


def model_deployment(name: str, namespace: str) -> Optional[Dict[str, Any]]:
    for md in model_deployments():
        if md['metadata']['name'] == name and md['metadata'].get('namespace') == namespace:
            return md
    return None


def deployment_ready(md: Dict[str, Any], replicas: int) -> bool:
    """Every group reports `replicas` ready and the Serving condition is True."""
    status = md.get('status') or {}
    groups = status.get('groups') or []
    serving = any(c.get('type') == 'Serving' and c.get('status') == 'True' for c in status.get('conditions') or [])
    return serving and bool(groups) and all(int(g.get('ready') or 0) == replicas for g in groups)


def rank_pods(deployment: str, namespace: str) -> List[Dict[str, Any]]:
    """The inference (rank) pods of a deployment, ready or not.

    SambaStack 3.0 names them inf-<deployment>-q-<group>-n-r<replica>-<rank>; the
    inf-<deployment>-cache-0 pod is not an inference pod and is left out.
    """
    prefix = f'inf-{deployment}-q-'
    out = []
    for p in kubectl_json('get', 'pods', '-n', namespace)['items']:
        name = p['metadata']['name']
        if not name.startswith(prefix):
            continue
        statuses = (p.get('status') or {}).get('containerStatuses') or []
        out.append(
            {
                'name': name,
                'node': (p.get('spec') or {}).get('nodeName'),
                'phase': (p.get('status') or {}).get('phase'),
                'ready': bool(statuses) and all(s.get('ready') for s in statuses),
            }
        )
    return out


def placement(deployment: str, namespace: str) -> Dict[str, Any]:
    """Which nodes (and hosts) the deployment's ready rank pods run on."""
    pods = rank_pods(deployment, namespace)
    hosts = {n['name']: n['host'] for n in nodes()}
    ready = [p for p in pods if p['ready']]
    used = sorted({p['node'] for p in ready if p['node']})
    return {
        'deployment': deployment,
        'namespace': namespace,
        'pods': [{**p, 'host': hosts.get(p['node'] or '', '')} for p in pods],
        'ready_pods': len(ready),
        'not_ready_pods': len(pods) - len(ready),
        'nodes': used,
        'hosts': sorted({hosts.get(n, '') for n in used}),
    }


def check_placement(
    deployment: str, namespace: str, expected_nodes: int, allowed_nodes: Optional[List[str]] = None
) -> Dict[str, Any]:
    """Raises if the deployment does not run on exactly `expected_nodes` nodes, one ready rank pod
    per node, all of them within `allowed_nodes` when given. Returns the placement on success."""
    pl = placement(deployment, namespace)
    problems = []
    if pl['not_ready_pods']:
        problems.append(f'{pl["not_ready_pods"]} rank pod(s) not ready')
    if pl['ready_pods'] != expected_nodes:
        problems.append(f'{pl["ready_pods"]} ready rank pods, expected {expected_nodes}')
    if len(pl['nodes']) != pl['ready_pods']:
        problems.append(f'{pl["ready_pods"]} ready rank pods on only {len(pl["nodes"])} node(s)')
    if allowed_nodes is not None:
        outside = sorted(set(pl['nodes']) - set(allowed_nodes))
        if outside:
            problems.append(f'pods on nodes outside the drawn racks: {", ".join(outside)}')
    if problems:
        raise KubectlError(f'{namespace}/{deployment}: ' + '; '.join(problems))
    return pl


def forbidden_env(deployment: str, namespace: str, names: List[str]) -> Dict[str, List[str]]:
    """Which of the environment variables `names` are set in each ready rank pod (pod -> names found).

    Used to refuse measuring on a deployment that runs with profiling or debug switches on. Reads
    the environment with `kubectl exec <pod> -- env`; raises if a pod cannot be read."""
    found: Dict[str, List[str]] = {}
    wanted = set(names)
    for p in rank_pods(deployment, namespace):
        if not p['ready']:
            continue
        out = kubectl('exec', p['name'], '-n', namespace, '--', 'env')
        hit = sorted({line.split('=', 1)[0] for line in out.splitlines() if '=' in line} & wanted)
        if hit:
            found[p['name']] = hit
    return found


def wait_for(predicate: Any, timeout_s: float, interval_s: float = 10.0, what: str = 'condition') -> None:
    deadline = time.monotonic() + timeout_s
    last_error = ''
    while time.monotonic() < deadline:
        try:
            if predicate():
                return
        except KubectlError as e:  # transient API errors: keep polling
            last_error = str(e)
        time.sleep(interval_s)
    raise KubectlError(
        f'timed out after {timeout_s:.0f}s waiting for {what}' + (f' ({last_error})' if last_error else '')
    )
