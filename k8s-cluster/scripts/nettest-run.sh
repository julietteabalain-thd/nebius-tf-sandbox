#!/usr/bin/env bash
# Network and NCCL measures between the two nettest pods (on two different nodes).
# Usage: scripts/nettest-run.sh [all|ping|iperf|rdma|nccl]
# Prints and saves everything in results/nettest-<date>/. Reads and measures only: it creates nothing in Nebius.
# A failing step does not stop the others: a failure can be the answer (e.g. RDMA forced but absent).
set -uo pipefail
cd "$(dirname "$0")/.."

STAGE="${1:-all}"
NS=nettest
OUT="results/nettest-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
RDZV_HOST="nettest-0.nettest"
RDZV_PORT=29500

k() { kubectl -n "$NS" "$@"; }
section() { printf '\n===== %s =====\n' "$1"; }
want() { [ "$STAGE" = all ] || [ "$STAGE" = "$1" ]; }

NODE0=$(k get pod nettest-0 -o jsonpath='{.spec.nodeName}')
NODE1=$(k get pod nettest-1 -o jsonpath='{.spec.nodeName}')
IP0=$(k get pod nettest-0 -o jsonpath='{.status.podIP}')
IP1=$(k get pod nettest-1 -o jsonpath='{.status.podIP}')
{
  section "placement"
  echo "nettest-0: node $NODE0, pod IP $IP0"
  echo "nettest-1: node $NODE1, pod IP $IP1"
} | tee "$OUT/00-placement.txt"
if [ "$NODE0" = "$NODE1" ]; then
  echo "ERROR: both pods are on the same node, the test would not cross the network." >&2
  exit 1
fi

stop_servers() { k exec nettest-1 -- sh -c 'pkill iperf3; pkill ib_write_bw' >/dev/null 2>&1 || true; }
trap stop_servers EXIT

if want ping; then
  section "ping nettest-0 -> nettest-1 (20 packets): RTT between the two nodes" | tee "$OUT/10-ping.txt"
  k exec nettest-0 -- ping -c 20 "$IP1" 2>&1 | tee -a "$OUT/10-ping.txt"
fi

if want iperf; then
  stop_servers
  k exec nettest-1 -- iperf3 -s -D
  sleep 2
  for streams in 1 4 8 16; do
    section "iperf3 TCP, $streams parallel stream(s), 10 s, nettest-0 -> nettest-1" | tee -a "$OUT/20-iperf3.txt"
    k exec nettest-0 -- iperf3 -c "$IP1" -P "$streams" -t 10 2>&1 | tee -a "$OUT/20-iperf3.txt"
  done
  section "iperf3 TCP reverse (nettest-1 -> nettest-0), 4 streams" | tee -a "$OUT/20-iperf3.txt"
  k exec nettest-0 -- iperf3 -c "$IP1" -P 4 -t 10 -R 2>&1 | tee -a "$OUT/20-iperf3.txt"
  stop_servers
fi

if want rdma; then
  section "RDMA: is a device visible in the pods?" | tee "$OUT/30-rdma.txt"
  DEV=$(k exec nettest-0 -- sh -c 'ibv_devices 2>/dev/null | tail -n +3 | awk "{print \$1}" | head -1')
  if [ -z "$DEV" ]; then
    echo "No RDMA device (ibv_devices is empty): RDMA is NOT possible in these pods. ib_write_bw skipped." | tee -a "$OUT/30-rdma.txt"
  else
    echo "Device found: $DEV. Trying ib_write_bw between the pods (best effort, RoCE or IB)." | tee -a "$OUT/30-rdma.txt"
    stop_servers
    k exec nettest-1 -- sh -c "ib_write_bw -d $DEV -D 5 >/tmp/ibw-server.log 2>&1 &"
    sleep 2
    k exec nettest-0 -- ib_write_bw -d "$DEV" -D 5 "$IP1" 2>&1 | tee -a "$OUT/30-rdma.txt"
    stop_servers
  fi
fi

# nccl_run <label> [VAR=value ...]: torchrun on both pods at once, rank 0 output is kept.
nccl_run() {
  local label="$1"; shift
  local file="$OUT/40-nccl-$label.txt"
  section "NCCL all_reduce: $label ($*)" | tee "$file"
  local rank
  for rank in 1 0; do
    local cmd=(timeout 300 env NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET "$@"
      torchrun --nnodes=2 --nproc_per_node=1 --node_rank=$rank
      --master_addr="$RDZV_HOST" --master_port=$RDZV_PORT /tmp/nccl_allreduce.py)
    if [ "$rank" = 1 ]; then
      k exec nettest-1 -- "${cmd[@]}" >"$OUT/40-nccl-$label-rank1.log" 2>&1 &
    else
      k exec nettest-0 -- "${cmd[@]}" 2>&1 | tee -a "$file"
    fi
  done
  wait
  echo "--- transport used (lines from the NCCL logs of both ranks)" | tee -a "$file"
  grep -hE 'NET/(Socket|IB)|Using network|Channel .* via|No device found|NCCL WARN' "$file" "$OUT/40-nccl-$label-rank1.log" | sort -u | tee -a "$file"
}

if want nccl; then
  nccl_run default
  nccl_run ib-disabled NCCL_IB_DISABLE=1
  # If this fails, NCCL could not use InfiniBand/RDMA: that is the proof it is not available.
  nccl_run ib-forced NCCL_NET=IB
fi

echo
echo "Results saved in $OUT/"
