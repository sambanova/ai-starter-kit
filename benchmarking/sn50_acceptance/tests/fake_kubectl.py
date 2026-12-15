#!/usr/bin/env python3
"""A fake `kubectl` for testing run_campaign.py and the placement check without a cluster.

State lives in the JSON file named by FAKE_KUBE_STATE:
  {"nodes": {"node-a": {"acpHost": "h1", ...labels}}, "nodes_per_instance": 2,
   "modeldeployments": {"ns/name": {...}}, "extra_pods": 0, "calls": []}

Supports what cluster.py and capture_env.sh call: get nodes / modeldeployments / pods (-o json,
other outputs print a stub), label nodes, apply -f - (a ModelDeployment: its rank pods are
scheduled at once on nodes matching the nodeSelector and reported ready), delete modeldeployment,
exec <pod> -- env (prints `pod_env`), config current-context. `extra_pods` adds that many ready
rank pods on top of the expected ones, to test that a wrong placement is caught.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List


def load() -> Dict[str, Any]:
    with open(os.environ['FAKE_KUBE_STATE']) as fh:
        st: Dict[str, Any] = json.load(fh)
    return st


def save(st: Dict[str, Any]) -> None:
    with open(os.environ['FAKE_KUBE_STATE'], 'w') as fh:
        json.dump(st, fh, indent=1)


def pods_for(st: Dict[str, Any], key: str) -> List[Dict[str, Any]]:
    ns, name = key.split('/', 1)
    md = st['modeldeployments'][key]
    spec = md['spec']
    replicas = int((spec.get('groups') or [{}])[0].get('minReplicas', 1))
    npi = st.get('nodes_per_instance', 2)
    # As in the operator: a group's nodeSelector replaces the spec-level one.
    selector = (spec.get('groups') or [{}])[0].get('nodeSelector') or spec.get('nodeSelector') or {}
    fits = sorted(n for n, labels in st['nodes'].items() if all(labels.get(k) == v for k, v in selector.items()))
    pods: List[Dict[str, Any]] = []
    for r in range(replicas):
        for k in range(npi):
            i = r * npi + k
            node = fits[i] if i < len(fits) else None
            pods.append(
                {
                    'metadata': {'name': f'inf-{name}-q-default-n-r{r}-{k}', 'namespace': ns},
                    'spec': {'nodeName': node},
                    'status': {'phase': 'Running' if node else 'Pending', 'containerStatuses': [{'ready': bool(node)}]},
                }
            )
    for e in range(int(st.get('extra_pods', 0))):
        spare = sorted(n for n in st['nodes'] if n not in {p['spec']['nodeName'] for p in pods})
        pods.append(
            {
                'metadata': {'name': f'inf-{name}-q-default-n-r9{e}-0', 'namespace': ns},
                'spec': {'nodeName': spare[0] if spare else fits[0]},
                'status': {'phase': 'Running', 'containerStatuses': [{'ready': True}]},
            }
        )
    pods.append(
        {
            'metadata': {'name': f'inf-{name}-cache-0', 'namespace': ns},
            'spec': {'nodeName': fits[0] if fits else None},
            'status': {'phase': 'Running', 'containerStatuses': [{'ready': True}]},
        }
    )
    return pods


def md_status(st: Dict[str, Any], key: str) -> Dict[str, Any]:
    md = st['modeldeployments'][key]
    replicas = int((md['spec'].get('groups') or [{}])[0].get('minReplicas', 1))
    ready_pods = [p for p in pods_for(st, key) if '-q-' in p['metadata']['name'] and p['spec']['nodeName']]
    ready = min(replicas, len(ready_pods) // st.get('nodes_per_instance', 2))
    return {
        'conditions': [{'type': 'Serving', 'status': 'True' if ready == replicas else 'False'}],
        'groups': [{'name': 'default', 'desired': replicas, 'ready': ready, 'mode': 'none'}],
        'servingNames': md.get('_servingNames', []),
    }


def main(argv: List[str]) -> int:
    args = [a for a in argv if not a.startswith('--request-timeout')]
    st = load()
    st.setdefault('calls', []).append(' '.join(args))
    save(st)
    out = None
    if args[:2] == ['config', 'current-context']:
        print('fake-context')
        return 0
    if args[0] == 'get':
        json_out = '-o' in args and args[args.index('-o') + 1] == 'json'
        kind = args[1]
        if kind == 'nodes':
            items = [{'metadata': {'name': n, 'labels': labels}} for n, labels in sorted(st['nodes'].items())]
        elif kind in ('modeldeployments', 'modeldeployment'):
            items = []
            for key, md in sorted(st['modeldeployments'].items()):
                ns, name = key.split('/', 1)
                items.append(
                    {'metadata': {'name': name, 'namespace': ns}, 'spec': md['spec'], 'status': md_status(st, key)}
                )
        elif kind == 'pods':
            ns = args[args.index('-n') + 1] if '-n' in args else None
            items = [
                p for key in st['modeldeployments'] if ns is None or key.startswith(ns + '/') for p in pods_for(st, key)
            ]
        else:
            print(f'fake kubectl: unsupported get {kind}', file=sys.stderr)
            return 1
        out = {'items': items} if json_out else None
        print(json.dumps(out) if out is not None else f'(fake kubectl stub for: {" ".join(args)})')
        return 0
    if args[:2] == ['label', 'nodes']:
        rest = [a for a in args[2:] if a != '--overwrite']
        change = rest[-1]
        for n in rest[:-1]:
            if change.endswith('-') and '=' not in change:
                st['nodes'][n].pop(change[:-1], None)
            else:
                k, v = change.split('=', 1)
                st['nodes'][n][k] = v
        save(st)
        return 0
    if args[:3] == ['apply', '-f', '-']:
        md = json.load(sys.stdin)
        key = f'{md["metadata"]["namespace"]}/{md["metadata"]["name"]}'
        st['modeldeployments'][key] = {'spec': md['spec'], '_servingNames': st.get('serving_names', [])}
        st.setdefault('applied', []).append(md['spec'])
        save(st)
        print(f'modeldeployment.sambanova.ai/{md["metadata"]["name"]} created')
        return 0
    if args[0] == 'exec' and args[-1] == 'env':
        for k, v in {'PATH': '/usr/bin', **st.get('pod_env', {})}.items():
            print(f'{k}={v}')
        return 0
    if args[:2] == ['delete', 'modeldeployment']:
        ns = args[args.index('-n') + 1]
        st['modeldeployments'].pop(f'{ns}/{args[2]}', None)
        save(st)
        return 0
    print(f'fake kubectl: unsupported command {" ".join(args)}', file=sys.stderr)
    return 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
