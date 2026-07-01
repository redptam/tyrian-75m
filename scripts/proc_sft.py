"""
Process OpenHermes 2.5 → SFT shards.

Each shard is a pair of binary files:
  sft_NNNNNN.tok.bin  — uint16 packed input_ids
  sft_NNNNNN.lbl.bin  — int32  packed labels (-100 = ignore, else token_id)

Run: python3 scripts/proc_sft.py
"""

import sys, time, random
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).parents[1]))

TOKENIZER_PATH = Path(__file__).parents[1] / "tokenizer" / "tokenizer.json"
OUT_DIR        = Path("/media/training/tyrian/sft/shards")
TOKENS_PER_SHARD = 1_000_000   # 1M tokens per shard
MAX_EXAMPLES   = 100_000
MAX_SEQ_LEN    = 2048
SEED           = 42

# Only include single-turn and short multi-turn examples to keep quality high
MAX_TURNS      = 4


def build_chatml(conversation: list, tok: Tokenizer):
    """
    Convert a list of {"role": ..., "content": ...} turns into packed
    (input_ids, labels) using ChatML format.

    Labels are -100 for every token except the assistant response content
    and the <|im_end|> that closes the assistant turn.
    """
    im_start = tok.token_to_id("<|im_start|>")
    im_end   = tok.token_to_id("<|im_end|>")

    # Encode a string without special token insertion
    def enc(s):
        return tok.encode(s, add_special_tokens=False).ids

    input_ids = []
    labels    = []

    for turn in conversation:
        role    = turn["role"]
        content = turn["content"].strip()

        # Header: <|im_start|>role\n
        header_ids = [im_start] + enc(role + "\n")
        # Content tokens
        content_ids = enc(content)
        # Footer: <|im_end|>\n
        footer_ids = [im_end] + enc("\n")

        if role == "assistant":
            # Mask header, predict content + im_end, mask trailing \n
            turn_input  = header_ids + content_ids + footer_ids
            turn_labels = (
                [-100] * len(header_ids)
                + content_ids
                + [im_end]
                + [-100] * (len(footer_ids) - 1)
            )
        else:
            turn_input  = header_ids + content_ids + footer_ids
            turn_labels = [-100] * len(turn_input)

        input_ids.extend(turn_input)
        labels.extend(turn_labels)

    assert len(input_ids) == len(labels)
    return input_ids, labels


class SFTShardWriter:
    def __init__(self, out_dir: Path):
        out_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir   = out_dir
        self.shard_idx = 0
        self.tok_buf   = []   # list of uint16
        self.lbl_buf   = []   # list of int32
        self.total_tokens   = 0
        self.total_examples = 0

        # Resume: find next shard index
        existing = sorted(out_dir.glob("sft_*.tok.bin"))
        if existing:
            last = int(existing[-1].stem.split("_")[1])
            self.shard_idx = last + 1
            for f in existing:
                self.total_tokens += f.stat().st_size // 2  # uint16

    def add(self, input_ids: list, labels: list):
        # Truncate to max seq len
        input_ids = input_ids[:MAX_SEQ_LEN]
        labels    = labels[:MAX_SEQ_LEN]

        self.tok_buf.extend(input_ids)
        self.lbl_buf.extend(labels)
        self.total_tokens   += len(input_ids)
        self.total_examples += 1

        if len(self.tok_buf) >= TOKENS_PER_SHARD:
            self._flush()

    def _flush(self):
        if not self.tok_buf:
            return
        tok_path = self.out_dir / f"sft_{self.shard_idx:06d}.tok.bin"
        lbl_path = self.out_dir / f"sft_{self.shard_idx:06d}.lbl.bin"
        # Write to .tmp then rename so the trainer never reads a partial shard
        tok_tmp = tok_path.with_suffix(".tmp")
        lbl_tmp = lbl_path.with_suffix(".tmp")
        np.array(self.tok_buf, dtype=np.uint16).tofile(tok_tmp)
        np.array(self.lbl_buf, dtype=np.int32 ).tofile(lbl_tmp)
        tok_tmp.rename(tok_path)
        lbl_tmp.rename(lbl_path)
        print(f"  wrote shard {self.shard_idx:06d}: {len(self.tok_buf):,} tokens", flush=True)
        self.shard_idx += 1
        self.tok_buf = []
        self.lbl_buf = []

    def close(self):
        self._flush()


def normalize_turn(turn: dict) -> dict | None:
    """Map OpenHermes role names to standard roles."""
    role_map = {
        "human":     "user",
        "user":      "user",
        "gpt":       "assistant",
        "assistant": "assistant",
        "system":    "system",
    }
    role = role_map.get(turn.get("from", "").lower())
    if role is None:
        return None
    content = (turn.get("value") or "").strip()
    if not content:
        return None
    return {"role": role, "content": content}


def main():
    from datasets import load_dataset

    tok = Tokenizer.from_file(str(TOKENIZER_PATH))

    print(f"Loading OpenHermes 2.5...")
    ds = load_dataset("teknium/OpenHermes-2.5", split="train", streaming=True)

    writer = SFTShardWriter(OUT_DIR)

    if writer.total_tokens > 0:
        print(f"Resuming: {writer.total_tokens:,} tokens already on disk.")

    rng = random.Random(SEED)
    count  = 0
    skip   = 0
    t0     = time.time()

    for row in ds:
        if count >= MAX_EXAMPLES:
            break

        raw_turns = row.get("conversations") or []

        # Normalize roles
        turns = [normalize_turn(t) for t in raw_turns]
        turns = [t for t in turns if t is not None]

        # Basic quality filters
        if not turns:
            skip += 1; continue
        if turns[0]["role"] == "assistant":
            skip += 1; continue  # must start with system or user
        if sum(1 for t in turns if t["role"] == "assistant") == 0:
            skip += 1; continue  # need at least one assistant turn
        if len([t for t in turns if t["role"] in ("user", "assistant")]) > MAX_TURNS * 2:
            turns = turns[:MAX_TURNS * 2 + (1 if turns[0]["role"] == "system" else 0)]

        input_ids, labels = build_chatml(turns, tok)

        # Skip if nothing to predict
        if all(l == -100 for l in labels):
            skip += 1; continue

        # Skip very short responses
        if sum(1 for l in labels if l != -100) < 10:
            skip += 1; continue

        writer.add(input_ids, labels)
        count += 1

        if count % 5000 == 0:
            elapsed = time.time() - t0
            print(f"  {count:,} examples  {writer.total_tokens/1e6:.1f}M tokens  "
                  f"{elapsed:.0f}s  ({skip} skipped)", flush=True)

    writer.close()

    elapsed = time.time() - t0
    print(f"\nDone: {count:,} examples → {writer.total_tokens/1e6:.1f}M tokens "
          f"in {len(list(OUT_DIR.glob('*.tok.bin')))} shards  ({elapsed:.0f}s)")
    print(f"Skipped: {skip}")


if __name__ == "__main__":
    main()
