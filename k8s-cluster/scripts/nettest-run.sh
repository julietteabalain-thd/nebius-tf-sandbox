#!/usr/bin/env bash
# Network and NCCL measures between the two nettest pods (on two different nodes).
# Usage: scripts/nettest-run.sh [all|ping|iperf|rdma|nccl|sendrecv|tuned]
#   all = ping, iperf, rdma, nccl (unchanged). sendrecv and tuned only run when named (they are not part of "all"):
#   sendrecv  point-to-point NCCL rank 0 -> 1 (pipeline parallelism pattern), TCP and IB, large and small messages
#   tuned     TCP with NCCL_SOCKET_NTHREADS / NCCL_NSOCKS_PERTHREAD (defaults 4 / 8), all-reduce and send/recv.
#             The effect of these settings is NOT verified: this stage measures it.
# NCCL_EXTRA_ENV="K=V K=V" scripts/nettest-run.sh nccl   adds env vars to every NCCL run (e.g. NCCL_IB_HCA=mlx5 for InfiniBand).
# IB_DEV=mlx5_3 selects the device of the ib_write_bw stage (default: the first one of ibv_devices).
# NS=nettest-hostnet scripts/nettest-run.sh ...   runs the same stages on the hostNetwork variant (k8s/nettest-hostnet).
# NCCL_SOCKET_IFNAME=eth0 scripts/nettest-run.sh nccl   pins the NCCL bootstrap/TCP interface (useful with hostNetwork).
# Prints and saves everything in results/nettest-<date>/. Reads and measures only: it creates nothing in Nebius.
# A failing step does not stop the others: a failure can be the answer (e.g. RDMA forced but absent).
set -uo pipefail
cd "$(dirname "$0")/.."

STAGE="${1:-all}"
NS="${NS:-nettest}"
OUT="results/nettest-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
RDZV_HOST="nettest-0.nettest"
RDZV_PORT=29500

k() { kubectl -n "$NS" "$@"; }
section() { printf '\n===== %s =====\n' "$1"; }
want() { [ "$STAGE" = all ] || [ "$STAGE" = "$1" ]; }
# Stages that only run when named explicitly.
only() { [ "$STAGE" = "$1" ]; }

NODE0=$(k get pod nettest-0 -o jsonpath='{.spec.nodeName}')
NODE1=$(k get pod nettest-1 -o jsonpath='{.spec.nodeName}')
IP0=$(k get pod nettest-0 -o jsonpath='{.status.podIP}')
IP1=$(k get pod nettest-1 -o jsonpath='{.status.podIP}')
{
  section "placement"
  echo "nettest-0: node $NODE0, pod IP $IP0"
  echo "nettest-1: node $NODE1, pod IP $IP1"
} | tee "$OUT/00-placement.txt"
# Exact configuration of this run, saved with the measures.
{
  echo "date: $(date -u +%FT%TZ)"
  echo "namespace: $NS | stage: $STAGE | NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-} | NCCL_EXTRA_ENV=${NCCL_EXTRA_ENV:-}"
  k get statefulset nettest -o json 2>/dev/null | jq -r '.spec.template.spec | "image: \(.containers[0].image) | hostNetwork: \(.hostNetwork // false) | privileged: \(.containers[0].securityContext.privileged // false) | gpu per pod: \(.containers[0].resources.limits["nvidia.com/gpu"])"'
  k get nodes -o json 2>/dev/null | jq -r '.items[] | "node \(.metadata.name): \(.metadata.labels["node.kubernetes.io/instance-type"] // "?")"'
} | tee "$OUT/config.txt"
if [ "$NODE0" = "$NODE1" ]; then
  echo "ERROR: both pods are on the same node, the test would not cross the network." >&2
  exit 1
fi

# With hostNetwork the pod IP is the node IP: use it directly instead of relying on the headless Service DNS.
[ "$NS" = nettest ] || RDZV_HOST="$IP0"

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
  DEV="${IB_DEV:-$(k exec nettest-0 -- sh -c 'ibv_devices 2>/dev/null | tail -n +3 | awk "{print \$1}" | head -1')}"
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

# Snapshot of the RDMA counters of nettest-0 (name value per line). They only grow if traffic goes through RDMA.
rdma_counters() {
  # Key = <device>:ports:<n>:<dir>:<counter>, so that several cards (mlx5_0...mlx5_7) do not collide.
  k exec nettest-0 -- sh -c 'for f in /sys/class/infiniband/*/ports/*/hw_counters/* /sys/class/infiniband/*/ports/*/counters/*; do [ -r "$f" ] && echo "$(echo "${f#/sys/class/infiniband/}" | tr / :) $(cat "$f" 2>/dev/null)"; done' 2>/dev/null
}

# nccl_run <label> [VAR=value ...]: torchrun on both pods at once, rank 0 output is kept.
# SCRIPT_ARGS (global, optional) are passed to nccl_allreduce.py.
nccl_run() {
  local label="$1"; shift
  local file="$OUT/40-nccl-$label.txt"
  local ifname=()
  [ -n "${NCCL_SOCKET_IFNAME:-}" ] && ifname=(NCCL_SOCKET_IFNAME="$NCCL_SOCKET_IFNAME")
  # shellcheck disable=SC2206
  [ -n "${NCCL_EXTRA_ENV:-}" ] && ifname+=(${NCCL_EXTRA_ENV})
  section "NCCL all_reduce: $label ($*)" | tee "$file"
  rdma_counters >"$OUT/.counters-before"
  local rank
  for rank in 1 0; do
    local cmd=(timeout 300 env NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET ${ifname[@]+"${ifname[@]}"} "$@"
      torchrun --nnodes=2 --nproc_per_node=1 --node_rank=$rank
      --master_addr="$RDZV_HOST" --master_port=$RDZV_PORT /tmp/nccl_allreduce.py ${SCRIPT_ARGS:-})
    if [ "$rank" = 1 ]; then
      k exec nettest-1 -- "${cmd[@]}" >"$OUT/40-nccl-$label-rank1.log" 2>&1 &
    else
      k exec nettest-0 -- "${cmd[@]}" 2>&1 | tee -a "$file"
    fi
  done
  wait
  rdma_counters >"$OUT/.counters-after"
  echo "--- transport used (lines from the NCCL logs of both ranks)" | tee -a "$file"
  grep -hE 'NET/(Socket|IB)|Using network|Channel .* via|No device found|NCCL WARN' "$file" "$OUT/40-nccl-$label-rank1.log" | sort -u | tee -a "$file"
  echo "--- GPUDirect RDMA (GDRDMA in the NCCL logs)" | tee -a "$file"
  if grep -qh 'GDRDMA' "$file" "$OUT/40-nccl-$label-rank1.log"; then echo "GDRDMA seen"; else echo "GDRDMA not seen (not proven)"; fi | tee -a "$file"
  echo "--- RDMA counters that changed on nettest-0 during this run (empty = no RDMA traffic)" | tee -a "$file"
  join <(sort "$OUT/.counters-before") <(sort "$OUT/.counters-after") |
    awk '$3 != $2 {print $1, "+" ($3 - $2)}
         $3 != $2 && $1 ~ /port_xmit_data$/ {x += ($3 - $2) * 4}
         $3 != $2 && $1 ~ /port_rcv_data$/ {r += ($3 - $2) * 4}
         END {if (x || r) print "TOTAL over all devices: xmit +" x " bytes, rcv +" r " bytes"}' | tee -a "$file"
  rm -f "$OUT/.counters-before" "$OUT/.counters-after"
}

if want nccl; then
  nccl_run default
  # Real TCP baseline. NCCL_IB_DISABLE=1 is not enough here: the external HPC-X plugin is still loaded and tries RDMA.
  nccl_run tcp-socket NCCL_NET=Socket
  # If this fails, NCCL could not use RDMA (RoCE): that is the proof it is not available.
  nccl_run ib-forced NCCL_NET=IB
  # Small messages (1 KiB - 1 MiB): the size that matters for latency, like the decode phase of an LLM.
  SCRIPT_ARGS="--min-kib 1 --max-kib 1024 --iters 200"
  nccl_run small-tcp-socket NCCL_NET=Socket
  nccl_run small-ib-forced NCCL_NET=IB
  SCRIPT_ARGS=""
fi

# Point-to-point (pipeline parallelism pattern). Large messages, then small ones (1 KiB - 8 MiB: activations).
if only sendrecv; then
  SCRIPT_ARGS="--op sendrecv"
  nccl_run sr-tcp-socket NCCL_NET=Socket
  nccl_run sr-ib NCCL_NET=IB
  SCRIPT_ARGS="--op sendrecv --min-kib 1 --max-kib 8192 --iters 200"
  nccl_run sr-small-tcp-socket NCCL_NET=Socket
  nccl_run sr-small-ib NCCL_NET=IB
  SCRIPT_ARGS=""
fi

# TCP with more sockets/threads. If busbw rises, part of the TCP/RDMA gap is NCCL's default tuning, not the transport.
if only tuned; then
  TUNED="NCCL_NET=Socket NCCL_SOCKET_NTHREADS=${NTHREADS:-4} NCCL_NSOCKS_PERTHREAD=${NSOCKS:-8}"
  # shellcheck disable=SC2086
  nccl_run tuned-tcp $TUNED
  SCRIPT_ARGS="--min-kib 1 --max-kib 8192 --iters 200"
  # shellcheck disable=SC2086
  nccl_run tuned-small-tcp $TUNED
  SCRIPT_ARGS="--op sendrecv"
  # shellcheck disable=SC2086
  nccl_run sr-tuned-tcp $TUNED
  SCRIPT_ARGS=""
fi

echo
echo "Results saved in $OUT/"
