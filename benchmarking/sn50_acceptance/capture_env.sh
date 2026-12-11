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

# Host CPU. kubernetes.io/arch=amd64 only means x86-64 (Intel or AMD), so never read the vendor
# from it. Use the CPU model only if the cluster publishes it (Node Feature Discovery labels).
# Reading lscpu or /proc/cpuinfo would need a privileged pod on the host, which this read-only
# script does not create, and the vcluster usually does not allow.
host_cpu() ( # subshell, so pipefail stays local and a kubectl failure reaches "(exit N)"
  set -o pipefail
  kubectl get nodes -o go-template='{{range .items}}{{.metadata.name}}{{"\t"}}{{index .metadata.labels "acpHost"}}{{"\t"}}{{index .metadata.labels "feature.node.kubernetes.io/cpu-model.vendor_id"}}{{"\t"}}{{index .metadata.labels "feature.node.kubernetes.io/cpu-model.family"}}{{"\t"}}{{index .metadata.labels "feature.node.kubernetes.io/cpu-model.id"}}{{"\n"}}{{end}}' \
  | while IFS=$'\t' read -r node host vendor family model; do
      if [ -n "$vendor" ] && [ "$vendor" != "<no value>" ]; then
        echo "$node ($host): host CPU vendor $vendor, family $family, model $model (NFD labels)"
      else
        echo "$node ($host): host CPU: not captured (confirm with infra)"
      fi
    done
)
echo "\$ host CPU from Node Feature Discovery labels" > "$OUT/host_cpu.txt"
host_cpu >> "$OUT/host_cpu.txt" 2>&1 || echo "(exit $?)" >> "$OUT/host_cpu.txt"

echo "Saved to $OUT"
cat "$OUT/host_cpu.txt"
grep -i -E "ignore_eos|bundle:" "$OUT/modeldeployments.yaml" || echo "Note: ENABLE_IGNORE_EOS not found in the ModelDeployments; outputs may stop before 512 tokens."
