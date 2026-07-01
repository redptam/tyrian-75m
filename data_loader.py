"""
Shard-based data loader for pre-training.

Each .bin shard is a raw uint16 file of 1M tokens.
The loader shuffles shards each epoch, assigns a non-overlapping
subset of sequences to each DDP rank, and streams batches to the GPU.

Memory usage: one shard (2 MB) in RAM at a time.
"""

import numpy as np
import torch
from pathlib import Path
from typing import Tuple


class TokenDataLoader:
    """
    Infinite iterator of (input_ids, labels) batches.

    input_ids : (batch_size, seq_len)  int64
    labels    : (batch_size, seq_len)  int64   — same tokens shifted +1

    Val split: every 200th shard (0.5%) is held out, regardless of dataset name.
    This distributes validation evenly in proportion to each dataset's size.
    """

    def __init__(
        self,
        shard_dir:  str,
        split:      str  = "train",   # "train" or "val"
        seq_len:    int  = 2048,
        batch_size: int  = 8,         # sequences per GPU per micro-step
        rank:       int  = 0,
        world_size: int  = 1,
        seed:       int  = 42,
        val_every:  int  = 200,       # hold out 1 of every val_every shards
    ):
        all_shards = sorted(Path(shard_dir).glob("*.bin"))
        assert all_shards, f"No .bin shards in {shard_dir} — run the data pipeline first."

        if split == "val":
            self.shards = [s for i, s in enumerate(all_shards) if i % val_every == 0]
        else:
            self.shards = [s for i, s in enumerate(all_shards) if i % val_every != 0]

        assert self.shards, f"No shards for split='{split}'"

        self.seq_len    = seq_len
        self.batch_size = batch_size
        self.rank       = rank
        self.world_size = world_size
        self.seed       = seed

        # Stored for _rescan_shards
        self._shard_dir = str(shard_dir)
        self._split     = split
        self._val_every = val_every

        self._epoch = 0
        self._iter  = None

        # Cumulative tokens consumed by this rank (used for progress tracking)
        self.tokens_consumed = 0

    # ------------------------------------------------------------------
    # Internal iterator
    # ------------------------------------------------------------------

    def _rescan_shards(self):
        """Re-glob the shard directory each epoch so new shards are picked up automatically."""
        all_shards = sorted(Path(self._shard_dir).glob("*.bin"))
        if self._split == "val":
            self.shards = [s for i, s in enumerate(all_shards) if i % self._val_every == 0]
        else:
            self.shards = [s for i, s in enumerate(all_shards) if i % self._val_every != 0]

    def _make_iter(self):
        self._rescan_shards()
        rng = np.random.default_rng(self.seed + self._epoch * 137)
        shard_order = rng.permutation(len(self.shards)).tolist()

        for si in shard_order:
            data = np.fromfile(str(self.shards[si]), dtype=np.uint16)

            # Total complete (input, label) pairs available in this shard
            n_seq = (len(data) - 1) // self.seq_len

            # Assign non-overlapping sequences to this rank
            my_idxs = rng.permutation(
                list(range(self.rank, n_seq, self.world_size))
            ).tolist()

            for i in range(0, len(my_idxs) - self.batch_size + 1, self.batch_size):
                batch = my_idxs[i : i + self.batch_size]
                x = np.stack([data[j * self.seq_len     : (j + 1) * self.seq_len    ] for j in batch])
                y = np.stack([data[j * self.seq_len + 1 : (j + 1) * self.seq_len + 1] for j in batch])

                xt = torch.from_numpy(x.astype(np.int64))
                yt = torch.from_numpy(y.astype(np.int64))
                self.tokens_consumed += xt.numel()
                yield xt, yt

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def __iter__(self):
        return self

    def __next__(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._iter is None:
            self._iter = self._make_iter()
        try:
            return next(self._iter)
        except StopIteration:
            self._epoch += 1
            self._iter = self._make_iter()
            return next(self._iter)

    def state_dict(self) -> dict:
        return {"epoch": self._epoch, "tokens_consumed": self.tokens_consumed}

    def load_state_dict(self, d: dict):
        """
        Approximate resume: restores epoch so shard shuffle is the same,
        then fast-forwards by consuming `tokens_consumed` tokens silently.
        Not byte-exact but gets us to within one shard of the checkpoint position.
        """
        target_epoch  = d.get("epoch", 0)
        target_tokens = d.get("tokens_consumed", 0)

        self._epoch = target_epoch
        self._iter  = self._make_iter()
        self.tokens_consumed = 0

        print(f"[DataLoader rank {self.rank}] Fast-forwarding to ~{target_tokens / 1e9:.2f}B tokens…", flush=True)
        skipped = 0
        skip_target = target_tokens - (self.batch_size * self.seq_len * 10)  # stop a bit early
        if skip_target <= 0:
            return

        for x, _ in self._iter:
            skipped += x.numel()
            if skipped >= skip_target:
                break
        self.tokens_consumed = skipped
        print(f"[DataLoader rank {self.rank}] Fast-forward done ({skipped / 1e9:.2f}B tokens skipped)", flush=True)

    def __len__(self) -> int:
        """Approximate number of batches per epoch for this rank."""
        total_seqs = 0
        for shard in self.shards:
            n = shard.stat().st_size // (2 * self.seq_len)
            total_seqs += n // self.world_size
        return total_seqs // self.batch_size
