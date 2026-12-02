"""NCCL benchmark with torch.distributed, run by torchrun on each pod.

--op allreduce (default): collective used by tensor parallelism (TP). Prints algbw (size / time) and
busbw (algbw * 2(n-1)/n), the same metrics as nccl-tests.
--op sendrecv: point-to-point transfer rank 0 -> rank 1, the pattern of pipeline parallelism (PP). Needs 2 ranks.
busbw = algbw = size / time (one direction).
Set NCCL_DEBUG=INFO to see which transport NCCL picks (NET/Socket, NET/IB, ...).
"""

import argparse
import os

import torch
import torch.distributed as dist


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-kib", type=int, default=8 * 1024)
    parser.add_argument("--max-kib", type=int, default=1024 * 1024)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--op", choices=["allreduce", "sendrecv"], default="allreduce")
    args = parser.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    rank, world = dist.get_rank(), dist.get_world_size()

    if rank == 0:
        print(f"torch {torch.__version__} | cuda {torch.version.cuda} | nccl {torch.cuda.nccl.version()}")
        print(f"gpu {torch.cuda.get_device_name()} | arch list {torch.cuda.get_arch_list()}")
        print(f"world size {world} | op {args.op}")
        print(f"{'size(KiB)':>10} {'time(us)':>10} {'algbw(GB/s)':>12} {'busbw(GB/s)':>12} {'busbw(Gbit/s)':>14}")

    if args.op == "sendrecv":
        assert world == 2, "sendrecv needs exactly 2 ranks"

    def step(tensor: torch.Tensor) -> None:
        if args.op == "allreduce":
            dist.all_reduce(tensor)
        elif rank == 0:
            dist.send(tensor, dst=1)
        else:
            dist.recv(tensor, src=0)

    size_kib = args.min_kib
    while size_kib <= args.max_kib:
        tensor = torch.ones(size_kib * 1024 // 4, dtype=torch.float32, device="cuda")
        for _ in range(args.warmup):
            step(tensor)
        torch.cuda.synchronize()
        dist.barrier()

        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(args.iters):
            step(tensor)
        end.record()
        torch.cuda.synchronize()

        seconds = start.elapsed_time(end) / 1000 / args.iters
        algbw = size_kib * 1024 / seconds / 1e9
        busbw = algbw * 2 * (world - 1) / world if args.op == "allreduce" else algbw
        if rank == 0:
            print(f"{size_kib:>10} {seconds * 1e6:>10.1f} {algbw:>12.2f} {busbw:>12.2f} {busbw * 8:>14.1f}")
        del tensor
        size_kib *= 2

    # Sanity check of the result itself, not only of the speed.
    if args.op == "allreduce":
        check = torch.ones(1024, device="cuda")
        dist.all_reduce(check)
        torch.cuda.synchronize()
        assert torch.all(check == world), f"all_reduce gave {check[0].item()}, expected {world}"
        expected = f"sum of ones = {world}"
    else:
        check = torch.full((1024,), 7.0, device="cuda") if rank == 0 else torch.zeros(1024, device="cuda")
        step(check)
        torch.cuda.synchronize()
        assert torch.all(check == 7.0), f"recv gave {check[0].item()}, expected 7.0"
        expected = "received 7.0"
    if rank == 0:
        print(f"correctness OK ({expected})")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
