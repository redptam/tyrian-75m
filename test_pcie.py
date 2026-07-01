"""
PCIe slot wiring and GPU-to-GPU bandwidth test.

Checks:
  1. PCIe link width on each GPU under load (proves x8/x8 vs x16/x4)
  2. GPU→GPU copy bandwidth for each direction
  3. NCCL all-reduce bandwidth (what DDP training actually uses)

Run: python3 test_pcie.py
"""

import subprocess
import time
import torch
import torch.distributed as dist
import os

SYSFS_DEVS = {
    0: "/sys/bus/pci/devices/0000:01:00.0",
    1: "/sys/bus/pci/devices/0000:02:00.0",
}

def read_link_width(gpu_idx: int) -> str:
    path = SYSFS_DEVS[gpu_idx] + "/current_link_width"
    try:
        return open(path).read().strip()
    except Exception:
        return "?"

def read_link_speed(gpu_idx: int) -> str:
    path = SYSFS_DEVS[gpu_idx] + "/current_link_speed"
    try:
        return open(path).read().strip()
    except Exception:
        return "?"

def benchmark_pcie():
    print("\n" + "=" * 60)
    print("  Tyrian PCIe / bandwidth test")
    print("=" * 60)

    n = torch.cuda.device_count()
    print(f"\nGPUs detected: {n}")
    for i in range(n):
        props = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {props.name}  ({props.total_memory // 1024**3} GB)")

    # ----------------------------------------------------------------
    # 1. Link widths under load
    # ----------------------------------------------------------------
    print("\n--- PCIe link width under load ---")

    SIZE = 1 * 1024**3  # 1 GB tensor to saturate PCIe

    tensors = []
    for i in range(n):
        with torch.cuda.device(i):
            t = torch.empty(SIZE // 4, dtype=torch.float32, device=f"cuda:{i}")
            tensors.append(t)

    # Warm-up: touch both tensors so the link wakes up
    for _ in range(3):
        for i in range(n):
            tensors[i].fill_(1.0)
    torch.cuda.synchronize()
    time.sleep(0.2)

    for i in range(n):
        width = read_link_width(i)
        speed = read_link_speed(i)
        print(f"  GPU {i}: {speed}  x{width}")

    # ----------------------------------------------------------------
    # 2. Host↔GPU bandwidth (PCIe unidirectional)
    # ----------------------------------------------------------------
    print("\n--- Host ↔ GPU bandwidth (pinned memory, 512 MB) ---")
    XFER = 512 * 1024**2  # 512 MB

    cpu_buf = torch.empty(XFER // 4, dtype=torch.float32, pin_memory=True)

    for direction in ("H→G", "G→H"):
        for i in range(n):
            gpu_buf = torch.empty(XFER // 4, dtype=torch.float32, device=f"cuda:{i}")
            # Warm-up
            for _ in range(3):
                if direction == "H→G":
                    gpu_buf.copy_(cpu_buf, non_blocking=False)
                else:
                    cpu_buf.copy_(gpu_buf, non_blocking=False)
            torch.cuda.synchronize(i)

            N_ITER = 10
            t0 = time.perf_counter()
            for _ in range(N_ITER):
                if direction == "H→G":
                    gpu_buf.copy_(cpu_buf, non_blocking=False)
                else:
                    cpu_buf.copy_(gpu_buf, non_blocking=False)
                torch.cuda.synchronize(i)
            elapsed = time.perf_counter() - t0

            bw = (XFER * N_ITER) / elapsed / 1e9
            print(f"  GPU {i} {direction}: {bw:.1f} GB/s")

    # ----------------------------------------------------------------
    # 3. GPU↔GPU P2P bandwidth
    # ----------------------------------------------------------------
    if n >= 2:
        print("\n--- GPU↔GPU P2P bandwidth (512 MB) ---")

        # Check P2P access
        can_p2p = torch.cuda.can_device_access_peer(0, 1)
        print(f"  P2P access enabled: {can_p2p}")
        if can_p2p:
            torch.cuda.device(0).can_access_peer(1)

        for src, dst in [(0, 1), (1, 0)]:
            src_buf = torch.empty(XFER // 4, dtype=torch.float32, device=f"cuda:{src}").fill_(1.0)
            dst_buf = torch.empty(XFER // 4, dtype=torch.float32, device=f"cuda:{dst}")

            # Warm-up
            for _ in range(3):
                dst_buf.copy_(src_buf, non_blocking=False)
                torch.cuda.synchronize(dst)

            N_ITER = 10
            t0 = time.perf_counter()
            for _ in range(N_ITER):
                dst_buf.copy_(src_buf, non_blocking=False)
                torch.cuda.synchronize(dst)
            elapsed = time.perf_counter() - t0

            bw = (XFER * N_ITER) / elapsed / 1e9
            print(f"  GPU {src}→GPU {dst}: {bw:.1f} GB/s")

    # ----------------------------------------------------------------
    # 4. NCCL all-reduce bandwidth (DDP's actual communication)
    # ----------------------------------------------------------------
    print("\n--- NCCL all-reduce (simulates DDP gradient sync) ---")

    # Spawn via torchrun since NCCL needs a process group
    print("  Run the following for NCCL test:")
    print("    torchrun --nproc_per_node=2 test_pcie.py --nccl")

    # ----------------------------------------------------------------
    # Re-read link widths after load
    # ----------------------------------------------------------------
    print("\n--- PCIe link width (end of test, links still warm) ---")
    for i in range(n):
        width = read_link_width(i)
        speed = read_link_speed(i)
        print(f"  GPU {i}: {speed}  x{width}")

    print()


def nccl_test():
    """Launched by torchrun --nproc_per_node=2 test_pcie.py --nccl"""
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    # Sizes to test: 1 MB, 10 MB, 100 MB, 500 MB
    sizes_mb = [1, 10, 100, 500]

    if rank == 0:
        print("\n--- NCCL all-reduce bandwidth ---")
        print(f"  {'Size':>8}  {'BW (GB/s)':>10}  {'Latency (ms)':>14}")
        print(f"  {'-'*8}  {'-'*10}  {'-'*14}")

    for size_mb in sizes_mb:
        n_floats = size_mb * 1024**2 // 4
        t = torch.ones(n_floats, device=device, dtype=torch.float32)

        # Warm-up
        for _ in range(5):
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
        torch.cuda.synchronize()

        N_ITER = 20
        dist.barrier()
        t0 = time.perf_counter()
        for _ in range(N_ITER):
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        bytes_moved = size_mb * 1024**2
        # all-reduce algorithm transfers 2*(n-1)/n * data ≈ 2x data for 2 GPUs
        effective_bytes = 2 * bytes_moved * N_ITER
        bw = effective_bytes / elapsed / 1e9
        lat_ms = (elapsed / N_ITER) * 1000

        if rank == 0:
            print(f"  {size_mb:>6} MB  {bw:>10.1f}  {lat_ms:>12.2f}")

    if rank == 0:
        print()

    dist.destroy_process_group()


if __name__ == "__main__":
    import sys
    if "--nccl" in sys.argv:
        nccl_test()
    else:
        benchmark_pcie()
