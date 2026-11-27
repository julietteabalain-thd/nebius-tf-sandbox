"""All-reduce benchmark with torch.distributed (NCCL), run by torchrun on each pod.

Prints algbw (size / time) and busbw (algbw * 2(n-1)/n), the same metrics as nccl-tests.
Set NCCL_DEBUG=INFO to see which transport NCCL picks (NET/Socket, NET/IB, ...).
"""

import argparse
import os

import torch
import torch.distributed as dist


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-mib", type=int, default=8)
    parser.add_argument("--max-mib", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    rank, world = dist.get_rank(), dist.get_world_size()

    if rank == 0:
        print(f"torch {torch.__version__} | cuda {torch.version.cuda} | nccl {torch.cuda.nccl.version()}")
        print(f"gpu {torch.cuda.get_device_name()} | arch list {torch.cuda.get_arch_list()}")
        print(f"world size {world}")
        print(f"{'size(MiB)':>10} {'time(ms)':>10} {'algbw(GB/s)':>12} {'busbw(GB/s)':>12} {'busbw(Gbit/s)':>14}")

    size_mib = args.min_mib
    while size_mib <= args.max_mib:
        tensor = torch.ones(size_mib * 1024 * 1024 // 4, dtype=torch.float32, device="cuda")
        for _ in range(args.warmup):
            dist.all_reduce(tensor)
        torch.cuda.synchronize()
        dist.barrier()

        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(args.iters):
            dist.all_reduce(tensor)
        end.record()
        torch.cuda.synchronize()

        seconds = start.elapsed_time(end) / 1000 / args.iters
        algbw = size_mib * 1024 * 1024 / seconds / 1e9
        busbw = algbw * 2 * (world - 1) / world
        if rank == 0:
            print(f"{size_mib:>10} {seconds * 1000:>10.2f} {algbw:>12.2f} {busbw:>12.2f} {busbw * 8:>14.1f}")
        del tensor
        size_mib *= 2

    # Sanity check of the result itself, not only of the speed.
    check = torch.ones(1024, device="cuda")
    dist.all_reduce(check)
    torch.cuda.synchronize()
    assert torch.all(check == world), f"all_reduce gave {check[0].item()}, expected {world}"
    if rank == 0:
        print(f"correctness OK (sum of ones = {world})")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
