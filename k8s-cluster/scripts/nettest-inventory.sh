#!/bin/sh
# Network and GPU inventory of a nettest pod (read-only). Same style as hardware-report.sh:
#   kubectl -n nettest exec -i nettest-0 -- sh -s < scripts/nettest-inventory.sh
#   or: task nettest:inventory   (both pods)
# Shows what is really there. A RDMA package installed does not prove that RDMA works.
section() { printf '\n===== %s =====\n' "$1"; }
run() { "$@" 2>&1 || echo "(failed: $*)"; }
have() { command -v "$1" >/dev/null 2>&1; }

section "host / node"
hostname
run uname -r

section "gpu, driver"
have nvidia-smi && run nvidia-smi --query-gpu=name,driver_version,memory.total,pci.bus_id --format=csv

section "torch, cuda, nccl, gpu architectures"
python -c "import torch; print('torch', torch.__version__, '| cuda', torch.version.cuda, '| nccl', torch.cuda.nccl.version()); print('gpu', torch.cuda.get_device_name(), torch.cuda.get_device_capability()); print('arch list', torch.cuda.get_arch_list())" 2>&1
echo "--- minimal GPU computation (fails if the B300 is not supported by this image)"
python -c "import torch; x=torch.randn(4096,4096,device='cuda'); y=x@x; torch.cuda.synchronize(); print('matmul ok', bool(torch.isfinite(y).all()))" 2>&1

section "network interfaces (pod)"
run ip -br addr
run ip route
run cat /etc/resolv.conf

section "interface details (speed, driver, MTU)"
for dev in $(ls /sys/class/net); do
  [ "$dev" = lo ] && continue
  echo "--- $dev: mtu $(cat /sys/class/net/$dev/mtu)"
  have ethtool && ethtool "$dev" 2>&1 | grep -E 'Speed|Duplex' || true
  have ethtool && ethtool -i "$dev" 2>&1 | grep -E '^driver|^version' || true
done

section "PCI network devices"
have lspci && run sh -c "lspci | grep -iE 'ethernet|infiniband|mellanox|network'" || echo "(lspci not found)"

section "RDMA: device files"
ls -l /dev/infiniband 2>&1 || echo "(no /dev/infiniband: no RDMA device visible in this pod)"

section "RDMA: ibverbs devices"
have ibv_devices && run ibv_devices || echo "(ibv_devices not found)"
have ibv_devinfo && run ibv_devinfo || true

section "RDMA: rdma link"
have rdma && run rdma link || echo "(rdma not found)"

section "RDMA: kernel (sysfs, shared with the node)"
ls /sys/class/infiniband 2>&1 || echo "(no /sys/class/infiniband)"

section "nvidia-smi topo -m"
have nvidia-smi && run nvidia-smi topo -m

section "NCCL environment variables"
env | grep -E '^NCCL|^NVIDIA_' || echo "(none)"
