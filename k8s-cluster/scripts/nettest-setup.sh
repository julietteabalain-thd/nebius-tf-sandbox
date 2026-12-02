#!/usr/bin/env bash
# Prepares the two nettest pods: installs the network tools and copies the NCCL script.
# NS=nettest-hostnet scripts/nettest-setup.sh targets the hostNetwork variant.
# Modifies the pods only (apt packages, one file in /tmp). Lost if a pod is recreated.
set -euo pipefail
cd "$(dirname "$0")/.."
NS="${NS:-nettest}"

for i in 0 1; do
  pod="nettest-$i"
  echo "===== $pod ====="
  kubectl -n "$NS" exec "$pod" -- sh -c '
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    # iperf3/ping/ethtool: network. rdma-core, ibverbs-utils, perftest, infiniband-diags: RDMA checks.
    apt-get install -y -qq iperf3 iputils-ping iproute2 ethtool pciutils rdma-core ibverbs-utils perftest infiniband-diags >/dev/null
  '
  kubectl -n "$NS" exec -i "$pod" -- sh -c 'cat > /tmp/nccl_allreduce.py' < scripts/nccl_allreduce.py
done
echo "Setup done."
