"""
Master data pipeline: runs all dataset processors in sequence.

Each processor is resumable — re-running this script after an interruption
will skip already-complete shards and continue where it left off.

Usage:
    python3 scripts/run_all.py               # run everything
    python3 scripts/run_all.py fineweb wiki  # run specific datasets

After completion, run:
    python3 scripts/run_all.py --stats       # print shard inventory
"""

import sys, time, subprocess
from pathlib import Path

SHARD_DIR = Path("/media/training/tyrian/data/shards")

# Ordered by size (largest first so we catch download issues early)
PIPELINE = [
    ("fineweb",        "scripts/proc_fineweb.py",        7_200_000_000),
    ("cosmopedia",     "scripts/proc_cosmopedia.py",     3_600_000_000),
    ("stackexchange",  "scripts/proc_stackexchange.py",  2_160_000_000),
    ("wikipedia",      "scripts/proc_wikipedia.py",        900_000_000),
    ("reddit",         "scripts/proc_reddit.py",           900_000_000),
    ("wildchat",       "scripts/proc_wildchat.py",         720_000_000),
    ("lmsys",          "scripts/proc_lmsys.py",            720_000_000),
    ("ultrachat",      "scripts/proc_ultrachat.py",        900_000_000),
    ("oasst2",         "scripts/proc_oasst2.py",           360_000_000),
    ("ultrafeedback",  "scripts/proc_ultrafeedback.py",    540_000_000),
]
TOTAL_TARGET = 18_000_000_000


def count_tokens(name: str) -> int:
    import numpy as np
    total = 0
    for f in sorted(SHARD_DIR.glob(f"{name}_*.bin")):
        total += f.stat().st_size // 2  # uint16 = 2 bytes
    return total


def print_stats():
    print(f"\n{'Dataset':<16} {'Target':>12} {'On disk':>12} {'Shards':>7} {'Done?':>6}")
    print("-" * 58)
    grand_total = 0
    for name, _, target in PIPELINE:
        on_disk = count_tokens(name)
        n_shards = len(list(SHARD_DIR.glob(f"{name}_*.bin")))
        done = "YES" if on_disk >= target else f"{on_disk / target * 100:.0f}%"
        print(f"{name:<16} {target / 1e9:>11.1f}B {on_disk / 1e9:>11.2f}B {n_shards:>7}  {done:>6}")
        grand_total += on_disk
    print("-" * 58)
    print(f"{'TOTAL':<16} {TOTAL_TARGET / 1e9:>11.1f}B {grand_total / 1e9:>11.2f}B")
    print()


def main():
    args = sys.argv[1:]

    if "--stats" in args:
        print_stats()
        return

    # Filter to requested datasets if specified
    requested = [a.lower() for a in args if not a.startswith("-")]
    pipeline  = [(n, s, t) for n, s, t in PIPELINE
                 if not requested or n in requested]

    print(f"\n{'='*60}")
    print(f"  Tyrian data pipeline — {len(pipeline)} datasets")
    print(f"  Target: {TOTAL_TARGET / 1e9:.0f}B tokens total")
    print(f"{'='*60}\n")

    t_overall = time.time()

    for name, script, target in pipeline:
        on_disk = count_tokens(name)
        if on_disk >= target:
            print(f"[{name}] Already complete ({on_disk / 1e9:.2f}B tokens). Skipping.\n")
            continue

        print(f"\n{'─'*50}")
        print(f"Starting: {name}  (need {(target - on_disk) / 1e9:.2f}B more tokens)")
        print(f"{'─'*50}")

        t0 = time.time()
        ret = subprocess.run(
            [sys.executable, script],
            cwd=str(Path(__file__).parents[1]),
        )
        elapsed = time.time() - t0

        if ret.returncode != 0:
            print(f"\n[ERROR] {name} exited with code {ret.returncode}. Continuing to next dataset.\n")
        else:
            final = count_tokens(name)
            print(f"[{name}] Finished in {elapsed / 60:.1f} min — {final / 1e9:.2f}B tokens on disk\n")

    total_elapsed = time.time() - t_overall
    print(f"\n{'='*60}")
    print(f"Pipeline complete in {total_elapsed / 3600:.1f}h")
    print_stats()


if __name__ == "__main__":
    main()
