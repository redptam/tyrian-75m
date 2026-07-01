"""
Shared utilities for the data pipeline.

ShardWriter:  buffers tokenized sequences and writes 1M-token binary shards.
              Each shard is a raw uint16 file of exactly SHARD_TOKENS tokens.
              Resumable — counts existing complete shards on init.

make_chatml:  formats {role, content} message lists into ChatML token sequences.
progress:     prints a compact progress line.
"""

import sys
import time
import numpy as np
from pathlib import Path
from typing import List

SHARD_TOKENS   = 1_048_576   # 1M tokens per shard → 2 MB as uint16
SHARD_DIR      = Path("/media/training/tyrian/data/shards")
TOKENIZER_PATH = Path("/home/redptam/tyrian/tokenizer/tokenizer.json")
ENCODE_BATCH   = 512         # documents per encode_batch call


class ShardWriter:
    def __init__(self, name: str, shard_dir: Path = SHARD_DIR):
        self.name = name
        self.shard_dir = Path(shard_dir)
        self.shard_dir.mkdir(parents=True, exist_ok=True)

        existing = sorted(self.shard_dir.glob(f"{name}_*.bin"))

        # Drop any partial final shard so we can resume cleanly
        if existing:
            last = existing[-1]
            if last.stat().st_size < SHARD_TOKENS * 2:
                last.unlink()
                existing = existing[:-1]
                print(f"[{name}] Dropped partial shard → resuming from shard {len(existing)}")

        self.n_complete      = len(existing)
        self.tokens_on_disk  = self.n_complete * SHARD_TOKENS
        self.shard_idx       = self.n_complete

        if self.n_complete:
            print(f"[{name}] {self.n_complete} complete shards already on disk "
                  f"({self.tokens_on_disk / 1e9:.2f}B tokens)")

        self.buf = np.empty(SHARD_TOKENS, dtype=np.uint16)
        self.pos = 0

    @property
    def total_tokens(self) -> int:
        return self.tokens_on_disk + self.pos

    def add(self, tokens: List[int]):
        i = 0
        while i < len(tokens):
            space = SHARD_TOKENS - self.pos
            n     = min(space, len(tokens) - i)
            self.buf[self.pos : self.pos + n] = tokens[i : i + n]
            self.pos += n
            i    += n
            if self.pos == SHARD_TOKENS:
                self._flush()

    def _flush(self):
        path = self.shard_dir / f"{self.name}_{self.shard_idx:06d}.bin"
        self.buf.tofile(str(path))
        self.shard_idx      += 1
        self.tokens_on_disk += SHARD_TOKENS
        self.pos             = 0

    def close(self):
        if self.pos:
            path = self.shard_dir / f"{self.name}_{self.shard_idx:06d}.bin"
            self.buf[: self.pos].tofile(str(path))
            self.tokens_on_disk += self.pos
            self.pos = 0
        total_shards = self.shard_idx + (1 if self.pos else 0)
        print(f"[{self.name}] Done — {self.tokens_on_disk / 1e9:.3f}B tokens "
              f"in {self.shard_idx} shards")


# ---------------------------------------------------------------------------
# ChatML helpers
# ---------------------------------------------------------------------------

def make_chatml_text(messages: List[dict]) -> str:
    out = ""
    for m in messages:
        role    = m.get("role", "user").strip()
        content = (m.get("content") or "").strip()
        if not content:
            continue
        out += f"<|im_start|>{role}\n{content}<|im_end|>\n"
    return out


def is_english(text: str) -> bool:
    """Very cheap English heuristic: ASCII ratio > 90%."""
    if not text:
        return False
    return sum(c.isascii() for c in text[:200]) / min(len(text), 200) > 0.9


# ---------------------------------------------------------------------------
# Progress printer
# ---------------------------------------------------------------------------

def progress(name: str, total: int, target: int, t0: float, tokens_run: int):
    elapsed = max(time.time() - t0, 1e-6)
    rate    = tokens_run / elapsed
    pct     = total / target * 100
    eta_h   = max(0, target - total) / max(rate, 1) / 3600
    print(
        f"[{name}] {total / 1e9:.2f}B / {target / 1e9:.1f}B  ({pct:.1f}%)"
        f"  |  {rate / 1e6:.2f}M tok/s  |  ETA {eta_h:.1f}h",
        flush=True,
    )
