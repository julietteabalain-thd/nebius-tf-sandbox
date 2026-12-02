# Network and distributed-inference tests on two GPU nodes

What these tests measure, which variable changes what, in which order to run them.

## What is tested

Three transports are compared (TCP, RoCE, InfiniBand), for the two ways of splitting a model:

- **Tensor parallelism (TP)**: every layer is cut in two, the two GPUs exchange partial results with an all-reduce at each layer. Latency-sensitive, small messages.
- **Pipeline parallelism (PP)**: the layers are cut in two groups, the activations go from one node to the other once per token (point-to-point send/recv).

## What each folder tests

| Folder | What it deploys | What it tests | Network |
|---|---|---|---|
| `k8s/nettest` | 2 pods, 1 GPU each, no vLLM | ping, iperf3, RDMA, NCCL all-reduce and send/recv | Pod network (CNI): TCP works, RDMA fails |
| `k8s/nettest-hostnet` | same pods, `hostNetwork` | same | Node network: TCP and RoCE both work |
| `k8s/nettest-ib` | same pods on 8-GPU nodes (GPU cluster), 1 GPU requested, `privileged` | same, plus: are the InfiniBand devices visible, is GPUDirect RDMA used | Pod network, InfiniBand — not tested yet |
| `k8s/nettest-ib-hostnet` | same, `hostNetwork` | InfiniBand compared with RoCE in the same network mode | Node network, InfiniBand |
| `k8s/vllm-distributed` | vLLM + Ray, one model over 2 nodes (2 pods, 2 disks) | tokens/s with TP and with PP, transport used by NCCL | One Kustomize overlay per mode (below) |

`nettest*` isolate the network: no model, a GPU micro-benchmark. `vllm-distributed` measures what a model gets from it. Neither creates the infrastructure: nodes and GPU cluster come from Terraform (`tf/cluster`).

Why RDMA fails in the pod network: the RDMA device (`mlx5_0`, a virtual function) exposes GIDs bound to the **Node's** interface. Behind the CNI, a pod only sees `eth0`; the kernel can't resolve the Node interface and the connection fails at INIT→RTR (`ibv_modify_qp ... No such device`). In `hostNetwork`, the pod shares the Node's network directly, so the device resolves and RDMA (RoCE) works.

`k8s/vllm-distributed/` is built with Kustomize (built into `kubectl`, no extra tool): `base/` holds what is common (TCP, pod network), each overlay changes only what the mode needs.

| `MODE` | Overlay | Network | Pods | Series |
|---|---|---|---|---|
| `tcp` (default) | `overlays/tcp` | Pod network, `NCCL_NET=Socket` | 1 GPU each | A |
| `roce` | `overlays/roce` | `hostNetwork`, `NCCL_NET=IB` | 1 GPU each | B |
| `ib` | `overlays/ib` | Pod network, `privileged`, ulimit initContainer, `NCCL_NET=IB`, `NCCL_IB_HCA=mlx5` | 1 GPU each, on 8-GPU nodes | C |
| `ib-hostnet` | `overlays/ib-hostnet` | `ib` + `hostNetwork` (fallback, or to compare with RoCE) | 1 GPU each, on 8-GPU nodes | C |
| `ib-8gpu` | `overlays/ib-8gpu` | `ib`, 8 GPUs per pod, 400 Gi disks | 8 GPUs each | D |

## Series

| Series | Nodes | GPUs used | Network | Parallelism |
|---|---|---|---|---|
| A | preset `1gpu-24vcpu-346gb` | 1 per node | TCP (`NCCL_NET=Socket`), pod network | TP=2, then PP=2 |
| B | same nodes as A | 1 per node | RoCE (`hostNetwork`, `NCCL_NET=IB`) | TP=2, then PP=2 |
| C | preset `8gpu-192vcpu-2768gb` + GPU cluster | 1 per node (`nvidia.com/gpu: 1`) | InfiniBand | TP=2, then PP=2 |
| D (optional) | same nodes as C | 8 per node | InfiniBand | TP=8 × PP=2, Qwen2.5-72B (Qwen2.5-7B has 28 attention heads, not divisible by 8) |

Why 1 GPU per node in C: it compares the network alone (InfiniBand, RoCE, TCP) with the same configuration, without NVLink or several cards distorting the comparison. Notes:
- A and B share the same nodes: only the overlay changes.
- C and D share the same nodes.
- Moving from A/B to C replaces the node group (preset and GPU cluster cannot be changed in place, per the Nebius docs).

## Variables

| Variable | Default | Read by | Changes |
|---|---|---|---|
| `MODE` | `tcp` | `scripts/vllm-dist-apply.sh` (chooses the overlay) | the network of the vLLM run (A, B, C, D) |
| `TP`, `PP` | 2, 1 (`ib-8gpu`: 8, 2) | same script, env of the StatefulSet | the parallelism. `TP × PP` must equal the number of GPUs (the script checks it) |
| `MODEL`, `MAX_MODEL_LEN` | `Qwen/Qwen2.5-7B-Instruct` (`ib-8gpu`: `Qwen/Qwen2.5-72B-Instruct`), 8192 | same | the model |
| `NCCL_SOCKET_NTHREADS`, `NCCL_NSOCKS_PERTHREAD` | not set | same (only if given) | "tuned TCP" line of series A |
| `NCCL_EXTRA_ENV="K=V K=V"` | empty | `vllm-dist-apply.sh` and `nettest-run.sh` | any NCCL variable (e.g. `NCCL_IB_HCA=mlx5`, `NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH`) |
| `NS` | set by the task | `scripts/nettest-*.sh` | which bench namespace |
| `NTHREADS`, `NSOCKS` | 4, 8 | `nettest-run.sh tuned` | values of the tuned TCP micro-benchmark |
| `IB_DEV` | first `ibv_devices` entry | `nettest-run.sh rdma` | device used by `ib_write_bw` |
| `CONCURRENCY`, `NUM_PROMPTS`, `INPUT_LEN`, `OUTPUT_LEN`, `SEED`, `WARMUP_PROMPTS` | `"1 16"`, 64, 512, 256, 0, 8 | `scripts/vllm-bench.sh` | the load. Keep them identical across all runs |
| `infiniband_fabric`, `preset`, `node_count`, `preemptible` | `null`, `1gpu-24vcpu-346gb`, 1, `true` | Terraform (`tfvars/*.tfvars.example`) | A/B (1 GPU) or C/D (8 GPUs + GPU cluster) |

Pass the variables in front of the command: `MODE=roce TP=1 PP=2 task vllm-dist:apply`.

## What each test measures

| Tool | Metric |
|---|---|
| NCCL all-reduce (`nettest*:run -- nccl`) | busbw and time per message size (8 KiB to 1 GiB) |
| NCCL send/recv (`nettest*:run -- sendrecv`) | bandwidth and latency, rank 0 → 1, 1 KiB to 1 GiB |
| NCCL logs (`NET/Socket`, `NET/IB`, `GDRDMA`) | which transport NCCL actually used |
| RDMA counters (`hw_counters`, `counters`, summed on all `mlx5_*`) | whether RDMA traffic happened |
| Tuned TCP line (`nettest*:run -- tuned`, `NCCL_SOCKET_NTHREADS` etc.) | same as all-reduce / send/recv, with more sockets and threads. Starting values (4 and 8) are a guess, not tuned |
| vLLM TP (`vllm-dist:bench`, `TP=2 PP=1`) | output tokens/s and TTFT/TPOT at concurrency 1 and 16 |
| vLLM PP (`vllm-dist:bench`, `TP=1 PP=2`) | same |
| 1-GPU baseline (`task bench`) | same bench, no network: the cost of the split |

## Order of execution

Run from `k8s-cluster/`. Cheapest first: do A and B before spending on 8-GPU nodes.

Prerequisites: `nebius` CLI profile (`task nebius:profile`), `allowed_cidrs` set in `tf/cluster/terraform.tfvars`, and enough B300 quota — check with `nebius quotas quota-allowance list --parent-id "$NEBIUS_PROJECT_ID"` (2 GPUs for A/B, 16 for C: 2 nodes × 8).

### 0. Offline checks (no cluster, free)

```bash
task tf:validate
MODE=roce TP=1 PP=2 task vllm-dist:render     # renders the manifest into results/, applies nothing
for m in tcp roce ib ib-hostnet ib-8gpu; do kubectl kustomize k8s/vllm-distributed/overlays/$m >/dev/null && echo "$m ok"; done
```

### Series A and B: 2 nodes, 1 GPU each

Copy the example, then creates the cluster and 2 billed nodes.

```bash
cp tf/cluster/tfvars/1gpu.tfvars.example tf/cluster/tfvars/1gpu.tfvars
task tf:init && task tf:validate
task tf:plan -- -var-file=tfvars/1gpu.tfvars          
task tf:apply -- -var-file=tfvars/1gpu.tfvars        # Billed
task kubeconfig && kubectl get nodes -o wide        # Modify (~/.kube/config)
```

**Network micro-benchmarks** (one bench at a time: a GPU is never shared).

```bash
task nettest:apply && task nettest:wait && task nettest:setup           
task nettest:run -- nccl                      # all-reduce (TP): default, TCP, RDMA forced (fails here), small messages
task nettest:run -- sendrecv                  # send/recv (PP)
task nettest:run -- tuned                     # TCP with more sockets and threads (effect not verified)
task nettest:delete                           # Delete the pods

task nettest-hostnet:apply && task nettest-hostnet:wait && task nettest-hostnet:setup
task nettest-hostnet:run -- nccl && task nettest-hostnet:run -- sendrecv
task nettest-hostnet:delete                   
```

Results go to `results/nettest-<date>/` with a `config.txt` (namespace, image, `hostNetwork`, nodes, extra variables); not committed (see `.gitignore`).

**1-GPU baseline** (only one node is used, the other is idle):

```bash
task k8s:apply && task k8s:wait               # billed
task bench                                    # vllm bench serve, same load as the distributed runs
task k8s:delete                               # deletes the pod and the disk
```

**vLLM distributed**: one run per (MODE, TP, PP). Delete between runs: the disks and the Ray cluster are not reusable across configurations.

```bash
MODE=tcp  TP=2 PP=1 task vllm-dist:apply      # billed: 2 pods, 2 disks
task vllm-dist:wait                           # first start: model download on each pod
task vllm-dist:verify                         # split, transport, counters (sends one request)
task vllm-dist:bench                          # load on the model; results/vllm-bench-<date>/
task vllm-dist:delete                         # deletes pods and disks

MODE=tcp  TP=1 PP=2 task vllm-dist:apply      # then wait, verify, bench, delete
MODE=tcp  TP=2 PP=1 NCCL_SOCKET_NTHREADS=4 NCCL_NSOCKS_PERTHREAD=8 task vllm-dist:apply   # tuned TCP line
MODE=roce TP=2 PP=1 task vllm-dist:apply
MODE=roce TP=1 PP=2 task vllm-dist:apply
```

Then delete the nodes when A and B are done (or go on with C, below, which replaces them):

```bash
task tf:destroy -- -var-file=tfvars/1gpu.tfvars
```

### Series C: 2 nodes, 8 GPUs each, InfiniBand, 1 GPU used



```bash
cp tf/cluster/tfvars/ib8.tfvars.example tf/cluster/tfvars/ib8.tfvars
task tf:plan -- -var-file=tfvars/ib8.tfvars         # GPU cluster + node group
task tf:apply -- -var-file=tfvars/ib8.tfvars        # billed
task kubeconfig && kubectl get nodes -o wide

task nettest-ib:apply && task nettest-ib:wait && task nettest-ib:setup
task nettest-ib:inventory
```

Check the inventory output for: `/dev/infiniband`, `ibv_devices`, `ibv_devinfo` (`link_layer: InfiniBand`), and `nvidia-smi -L` (how many GPUs the pod sees — `privileged` could expose all 8, which would no longer be a "1 GPU" series).

If no InfiniBand device is visible, the Nebius docs point to installing the NVIDIA Network Operator (required without the managed image, per their page https://docs.nebius.com/kubernetes/gpu/set-up — check the chart version there first):

```bash
helm install network-operator oci://cr.eu-north1.nebius.cloud/marketplace/nebius/nvidia-network-operator/chart/network-operator --version 25.7.0 -n nvidia-network-operator --create-namespace --wait
kubectl get nicclusterpolicy.mellanox.com nic-cluster-policy -n nvidia-network-operator -o json | jq -r '.status'    # expect "state": "ready"
```

Then recreate the pods (`task nettest-ib:delete`, `task nettest-ib:apply`) and run the inventory again.

```bash
NCCL_EXTRA_ENV="NCCL_IB_HCA=mlx5" task nettest-ib:run -- rdma
NCCL_EXTRA_ENV="NCCL_IB_HCA=mlx5" task nettest-ib:run -- nccl
NCCL_EXTRA_ENV="NCCL_IB_HCA=mlx5" task nettest-ib:run -- sendrecv
task nettest-ib:delete

# Same micro-benchmarks in hostNetwork: InfiniBand vs RoCE in the same network mode
task nettest-ib-hostnet:apply && task nettest-ib-hostnet:wait && task nettest-ib-hostnet:setup
NCCL_EXTRA_ENV="NCCL_IB_HCA=mlx5" task nettest-ib-hostnet:run -- nccl
NCCL_EXTRA_ENV="NCCL_IB_HCA=mlx5" task nettest-ib-hostnet:run -- sendrecv
task nettest-ib-hostnet:delete
```

vLLM in pod network (`MODE=ib`); use `MODE=ib-hostnet` only if the pod network does not see the InfiniBand device:

```bash
MODE=ib TP=2 PP=1 task vllm-dist:apply        # then wait, verify, bench, delete
MODE=ib TP=1 PP=2 task vllm-dist:apply
```

`vllm-dist:verify` shows `NET/IB`, the RDMA counters of all cards, and whether `GDRDMA` appears. GPUDirect RDMA is "proven" only if `GDRDMA` is in the NCCL logs; otherwise write "not proven" in the results.

### Series D (optional): 8 GPUs per node, TP=8 × PP=2

Same nodes as C, nothing to recreate. The model Qwen2.5-72B-Instruct weighs about 145 GB: each pod downloads it on its own 400 Gi disk, which takes a long time while the nodes are billed.

```bash
MODE=ib-8gpu task vllm-dist:apply             # defaults: TP=8 PP=2, Qwen2.5-72B-Instruct
task vllm-dist:wait && task vllm-dist:verify && task vllm-dist:bench
task vllm-dist:delete
```

## Cleanup (cost)

Nodes are billed as long as they exist, even idle or while a model downloads. Do not leave them on between sessions. 8-GPU nodes are the most expensive part: destroy them as soon as C (and D) are done.

```bash
task vllm-dist:delete          # deletes pods and disks (disks are created by Kubernetes, outside Terraform)
task k8s:delete                # deletes the 1-GPU baseline, if deployed
task tf:destroy -- -var-file=tfvars/ib8.tfvars    # deletes nodes, GPU cluster and Kubernetes cluster (same -var-file as apply)
terraform -chdir=tf/cluster state list # should return nothing if everything has been deleted
```

Check afterwards in the console or with the `nebius` CLI that no disk, load balancer or GPU cluster is left.

## Results (series A and B, 2 nodes `gpu-b300-sxm` `1gpu-24vcpu-346gb`, `uk-south1`)

**How to read the vLLM numbers below**:
- **Concurrency**: how many requests `vllm bench serve` sends to the server *at the same time*. Concurrency 1 = one request after another (no overlap). Concurrency 16 = 16 requests in flight together, competing for the same GPUs — this is what shows whether the server/network holds up under load, not just raw single-request speed.
- **Total tok/s**: total number of tokens processed per second, *prompt tokens + generated tokens combined*, summed across all concurrent requests. This is the throughput number in the table below. (`vllm bench serve` also reports "output tok/s", generated tokens only, excluding the prompt — not used here, to keep a single consistent metric across all rows.)
- **TTFT** (Time To First Token): delay between sending the request and receiving the first generated token. What a user actually waits for before a response starts streaming. Given as the range observed at concurrency 1 to concurrency 16 (it grows under load, since requests share the GPUs).

| | TCP, pod network | RoCE, `hostNetwork` |
|---|---|---|
| NCCL all-reduce (TP), busbw | ≈ 13.3 Gbit/s, flat across sizes | up to ≈ 160 Gbit/s |
| NCCL send/recv (PP), bandwidth | ≈ 23–25 Gbit/s | up to ≈ 226 Gbit/s |
| NCCL all-reduce, `NCCL_NET=IB` forced | fails: `ibv_modify_qp ... No such device` | works |
| vLLM TP=2, PP=1, total tok/s (c=1 → c=16), TTFT | 827 → 12405, 16–38 ms | 533 → 6481, 40–80 ms |
| vLLM TP=1, PP=2, total tok/s (c=1 → c=16), TTFT | 278 → 1859, 182–379 ms | 781 → 7577, 18–37 ms |
| vLLM TP=2, PP=1, tuned TCP (`NTHREADS=4 NSOCKS=8`) vs re-run RoCE, total tok/s (c=1 → c=16), TTFT | 145 → 2226, 64–128 ms | 647 → 7718, 38–74 ms |

The first TP=2/PP=1 row (plain TCP vs RoCE) showed TCP with a *higher* tok/s than RoCE at concurrency 16, which didn't match the NCCL micro-benchmark above it. Re-running TP=2/PP=1 with **tuned** TCP (last row) resolves it: RoCE is ≈3.5x faster than tuned TCP at concurrency 16, consistent with the micro-benchmark. The plain-TCP vs RoCE row above is kept for the record, but the tuned-TCP comparison is the one to trust for TP.

InfiniBand (series C/D) not tested yet: no access to 8-GPU nodes / GPU cluster at the time of writing.

