"""
SFT data loader.

Reads paired .tok.bin / .lbl.bin shard files and yields
(input_ids, labels) batches with proper loss masking preserved.
"""

import numpy as np
import torch
from pathlib import Path
from typing import Tuple


class SFTDataLoader:
    """
    Infinite iterator over SFT shards.

    input_ids : (batch_size, seq_len)  int64
    labels    : (batch_size, seq_len)  int64   (-100 = ignore)
    """

    def __init__(
        self,
        shard_dir:  str,
        split:      str = "train",    # "train" or "val"
        seq_len:    int = 2048,
        batch_size: int = 4,
        rank:       int = 0,
        world_size: int = 1,
        seed:       int = 42,
        val_every:  int = 20,         # hold out 1 of every val_every shards
    ):
        tok_shards = sorted(Path(shard_dir).glob("sft_*.tok.bin"))
        assert tok_shards, f"No SFT shards in {shard_dir} — run scripts/proc_sft.py first."

        if split == "val":
            self.tok_shards = [s for i, s in enumerate(tok_shards) if i % val_every == 0]
        else:
            self.tok_shards = [s for i, s in enumerate(tok_shards) if i % val_every != 0]

        assert self.tok_shards, f"No shards for split='{split}'"

        self.seq_len    = seq_len
        self.batch_size = batch_size
        self.rank       = rank
        self.world_size = world_size
        self.seed       = seed
        self._shard_dir = str(shard_dir)
        self._split     = split
        self._val_every = val_every

        self._epoch = 0
        self._iter  = None
        self.tokens_consumed = 0

    def _lbl_path(self, tok_path: Path) -> Path:
        return tok_path.with_suffix("").with_suffix(".lbl.bin")

    def _rescan(self):
        all_shards = sorted(Path(self._shard_dir).glob("sft_*.tok.bin"))
        if self._split == "val":
            self.tok_shards = [s for i, s in enumerate(all_shards) if i % self._val_every == 0]
        else:
            self.tok_shards = [s for i, s in enumerate(all_shards) if i % self._val_every != 0]

    def _make_iter(self):
        self._rescan()   # pick up any shards written since last epoch
        rng = np.random.default_rng(self.seed + self._epoch * 137)
        shard_order = rng.permutation(len(self.tok_shards)).tolist()

        for si in shard_order:
            tok_path = self.tok_shards[si]
            lbl_path = self._lbl_path(tok_path)

            tok_data = np.fromfile(str(tok_path), dtype=np.uint16).astype(np.int64)
            lbl_data = np.fromfile(str(lbl_path), dtype=np.int32 ).astype(np.int64)
            assert len(tok_data) == len(lbl_data), \
                f"Token/label length mismatch in {tok_path.name}"

            n_seq  = (len(tok_data) - 1) // self.seq_len
            my_idxs = rng.permutation(
                list(range(self.rank, n_seq, self.world_size))
            ).tolist()

            for i in range(0, len(my_idxs) - self.batch_size + 1, self.batch_size):
                batch = my_idxs[i : i + self.batch_size]

                x = np.stack([tok_data[j * self.seq_len     : (j + 1) * self.seq_len    ] for j in batch])
                y = np.stack([lbl_data[j * self.seq_len + 1 : (j + 1) * self.seq_len + 1] for j in batch])

                xt = torch.from_numpy(x)
                yt = torch.from_numpy(y)
                self.tokens_consumed += xt.numel()
                yield xt, yt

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
        self._epoch = d.get("epoch", 0)
        self._iter  = self._make_iter()
        self.tokens_consumed = 0

    def num_epochs_done(self) -> int:
        return self._epoch
