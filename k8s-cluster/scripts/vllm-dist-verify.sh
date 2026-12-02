#!/usr/bin/env bash
# Read-only proof that the model is really split over the two nodes and that data crosses the network.
# Usage: scripts/vllm-dist-verify.sh      (env: NS, default vllm-dist)
# RDMA counters are summed over all RDMA devices of the pod (mlx5_0 ... mlx5_7 with 8 cards).
# Sends ONE chat request in the middle (costs nothing, but it does run the model).
set -uo pipefail
cd "$(dirname "$0")/.."
NS="${NS:-vllm-dist}"
OUT="results/vllm-dist-$(date +%Y%m%d-%H%M%S).txt"
mkdir -p results
k() { kubectl -n "$NS" "$@"; }
section() { printf '\n===== %s =====\n' "$1"; }

{
  section "0. Configuration of this deployment (mode, TP, PP, network)"
  k get statefulset vllm-dist -o json | jq '{image: .spec.template.spec.containers[0].image, hostNetwork: (.spec.template.spec.hostNetwork // false),
    privileged: (.spec.template.spec.containers[0].securityContext.privileged // false), gpu_per_pod: .spec.template.spec.containers[0].resources.limits["nvidia.com/gpu"],
    env: (.spec.template.spec.containers[0].env | map(select(.value != null) | {(.name): .value}) | add)}'

  section "1. Where are the pods? (two different nodes expected)"
  k get pods -o wide

  section "2. Ray cluster: 2 nodes and 2 GPUs expected"
  k exec vllm-dist-0 -- ray status

  section "3. GPU of each pod (one distinct GPU per node)"
  for p in vllm-dist-0 vllm-dist-1; do
    echo "--- $p"; k exec "$p" -- nvidia-smi --query-gpu=name,uuid,memory.used,memory.total --format=csv,noheader
  done

  section "4. vLLM logs: parallelism and weights per GPU (about half of the model each)"
  k logs vllm-dist-0 | grep -E "tensor_parallel_size|pipeline_parallel_size|Model loading took|GPU KV cache size|world_size|TP rank|ray" | sort -u | head -30

  section "5. NCCL transport actually used (NET/Socket = TCP, NET/IB = RDMA)"
  k logs vllm-dist-0 | grep -E "Channel .* via|Using network|NET/IB : Using|NCCL WARN" | sed 's/^[^N]*//' | sort -u | head -20
  echo "--- GPUDirect RDMA: lines with GDRDMA in the logs of both pods (none = not proven)"
  for p in vllm-dist-0 vllm-dist-1; do k logs "$p" | grep -m3 "GDRDMA" | sed "s/^/$p: /"; done
  echo "(end of GDRDMA lines)"

  section "6. Traffic before / after one request: eth0 (TCP) and RDMA port counters (RDMA bypasses eth0 counters)"
  rx() { k exec "$1" -- cat /sys/class/net/eth0/statistics/rx_bytes /sys/class/net/eth0/statistics/tx_bytes | paste -sd' ' -; }
  # RDMA port counters, in units of 4 bytes: xmit then rcv (empty if the device is not visible in the pod).
  # Sum over all devices and ports. Prints nothing if the pod sees no RDMA device.
  ib() { k exec "$1" -- sh -c 'ls /sys/class/infiniband/*/ports/*/counters/port_xmit_data >/dev/null 2>&1 || exit 0; x=0; r=0; for f in /sys/class/infiniband/*/ports/*/counters/port_xmit_data; do x=$((x + $(cat "$f"))); done; for f in /sys/class/infiniband/*/ports/*/counters/port_rcv_data; do r=$((r + $(cat "$f"))); done; echo "$x $r"'; }
  B0=$(rx vllm-dist-0); B1=$(rx vllm-dist-1); I0=$(ib vllm-dist-1)
  VLLM_NS="$NS" VLLM_SVC=vllm-dist MAX_TOKENS=128 scripts/chat.sh "Explain in three sentences what a GPU is." >/dev/null 2>&1 && echo "request OK" || echo "request FAILED"
  A0=$(rx vllm-dist-0); A1=$(rx vllm-dist-1); I1=$(ib vllm-dist-1)
  echo "vllm-dist-0 rx tx before: $B0 | after: $A0"
  echo "vllm-dist-1 rx tx before: $B1 | after: $A1"
  echo "worker (vllm-dist-1) delta: rx +$(( $(echo "$A1" | cut -d' ' -f1) - $(echo "$B1" | cut -d' ' -f1) )) bytes, tx +$(( $(echo "$A1" | cut -d' ' -f2) - $(echo "$B1" | cut -d' ' -f2) )) bytes"
  if [ -n "$I0" ] && [ -n "$I1" ]; then
    echo "worker RDMA port counters (xmit rcv, x4 = bytes) before: $I0 | after: $I1"
    echo "worker RDMA delta: xmit +$(( ($(echo "$I1" | cut -d' ' -f1) - $(echo "$I0" | cut -d' ' -f1)) * 4 )) bytes, rcv +$(( ($(echo "$I1" | cut -d' ' -f2) - $(echo "$I0" | cut -d' ' -f2)) * 4 )) bytes"
  else
    echo "RDMA port counters not readable in the worker pod."
  fi
} 2>&1 | tee "$OUT"
echo; echo "Saved in $OUT"
