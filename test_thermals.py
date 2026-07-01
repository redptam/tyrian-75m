"""
GPU thermal stress test.
Runs heavy matmuls on both GPUs simultaneously and logs temperatures every 5s.
Let it run for ~10 minutes to reach thermal equilibrium.

Usage: python3 test_thermals.py
Stop with Ctrl+C — prints a summary on exit.
"""

import time
import threading
import subprocess
import torch

DURATION_S   = 600   # 10 minutes — long enough to reach steady state
LOG_INTERVAL = 5     # seconds between temp readings
MATRIX_SIZE  = 8192  # matmul dimension — large enough to fully saturate the GPU


def stress_gpu(gpu_idx: int, stop_event: threading.Event):
    device = torch.device(f"cuda:{gpu_idx}")
    a = torch.randn(MATRIX_SIZE, MATRIX_SIZE, device=device, dtype=torch.bfloat16)
    b = torch.randn(MATRIX_SIZE, MATRIX_SIZE, device=device, dtype=torch.bfloat16)
    while not stop_event.is_set():
        torch.matmul(a, b)
        torch.cuda.synchronize(device)


def read_temps():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,temperature.gpu,fan.speed,power.draw",
         "--format=csv,noheader,nounits"],
        text=True,
    )
    rows = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        idx, temp, fan, power = int(parts[0]), int(parts[1]), parts[2], parts[3]
        rows.append((idx, temp, fan, power))
    return sorted(rows)


def main():
    n = torch.cuda.device_count()
    print(f"GPUs: {n}")
    for i in range(n):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")

    print(f"\nStressing all GPUs for up to {DURATION_S}s — Ctrl+C to stop early.\n")
    print(f"{'Time':>6}  " + "  ".join(f"GPU{i} temp  fan  power" for i in range(n)))
    print("-" * (8 + n * 28))

    stop_event = threading.Event()
    threads = [
        threading.Thread(target=stress_gpu, args=(i, stop_event), daemon=True)
        for i in range(n)
    ]
    for t in threads:
        t.start()

    log = []  # (elapsed, [(idx, temp, fan, power), ...])
    t_start = time.time()

    try:
        while True:
            elapsed = time.time() - t_start
            if elapsed >= DURATION_S:
                break

            rows = read_temps()
            log.append((elapsed, rows))

            line = f"{elapsed:5.0f}s  "
            line += "  ".join(
                f"{temp:>3}°C  {fan:>3}%  {power:>6}W" if fan != "[N/A]"
                else f"{temp:>3}°C  N/A  {power:>6}W"
                for _, temp, fan, power in rows
            )
            print(line, flush=True)
            time.sleep(LOG_INTERVAL)

    except KeyboardInterrupt:
        print("\nStopped early.")
    finally:
        stop_event.set()

    if not log:
        return

    print("\n--- Summary ---")
    temps_by_gpu = {i: [] for i in range(n)}
    for _, rows in log:
        for idx, temp, _, _ in rows:
            temps_by_gpu[idx].append(temp)

    for i in range(n):
        temps = temps_by_gpu[i]
        if temps:
            print(f"  GPU {i}: min {min(temps)}°C  max {max(temps)}°C  "
                  f"final {temps[-1]}°C  (over {len(temps)} samples)")


if __name__ == "__main__":
    main()
