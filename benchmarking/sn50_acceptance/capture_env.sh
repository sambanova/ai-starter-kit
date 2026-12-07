#!/usr/bin/env bash
# Saves what the cluster says about itself, for Table 1 and for reproducibility.
# Run it next to each set of measurements, with KUBECONFIG pointing at the cluster.
#   ./capture_env.sh                 -> ../data/sn50_acceptance/env/<timestamp>/
#   ./capture_env.sh <output folder>
# Read-only: it only runs kubectl get/describe and helm list. Looks in all namespaces
# (SambaStack 3.0 deploys into "sambastack", not "default").
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${1:-$HERE/../data/sn50_acceptance/env/$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$OUT"

run() { # run <file> <command...>; keeps going if a command fails
  local file="$1"; shift
  echo "\$ $*" > "$OUT/$file"
  "$@" >> "$OUT/$file" 2>&1 || echo "(exit $?)" >> "$OUT/$file"
}

run context.txt          kubectl config current-context
run nodes.txt            kubectl get nodes -o wide --show-labels
run node_info.txt        kubectl get nodes -o jsonpath='{range .items[*]}{.metadata.name}{"\t"}{.status.nodeInfo.osImage}{"\t"}{.status.nodeInfo.kernelVersion}{"\t"}{.status.nodeInfo.containerRuntimeVersion}{"\n"}{end}'
run modeldeployments.yaml kubectl get modeldeployments -A -o yaml
run pods.txt             kubectl get pods -A -o wide
run pod_images.txt       kubectl get pods -A -o jsonpath='{range .items[*]}{.metadata.namespace}{"/"}{.metadata.name}{"\t"}{range .spec.containers[*]}{.image}{" "}{end}{"\n"}{end}'
run helm.txt             helm list -A

echo "Saved to $OUT"
grep -i -E "ignore_eos|bundle:" "$OUT/modeldeployments.yaml" || echo "Note: ENABLE_IGNORE_EOS not found in the ModelDeployments; outputs may stop before 512 tokens."
