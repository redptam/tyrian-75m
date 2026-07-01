"""
Process Cosmopedia → tokenized shards.
Target: 3.6B tokens across all subsets.

Run: python3 scripts/proc_cosmopedia.py
"""

import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))

from tokenizers import Tokenizer
from datasets import load_dataset
from scripts.shard_writer import ShardWriter, TOKENIZER_PATH, progress, ENCODE_BATCH

NAME   = "cosmopedia"
TARGET = 3_600_000_000

# All Cosmopedia subsets in roughly descending quality order
SUBSETS = [
    "web_samples_v2",
    "web_samples_v1",
    "stories",
    "stanford",
    "openstax",
    "khanacademy",
    "wikihow",
    "auto_math_text",
]

def main():
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    bos = tok.token_to_id("<bos>")
    eos = tok.token_to_id("<eos>")

    writer = ShardWriter(NAME)

    if writer.total_tokens >= TARGET:
        print(f"[{NAME}] Already at target ({writer.total_tokens / 1e9:.2f}B). Skipping.")
        return

    to_skip = writer.tokens_on_disk
    skipped = 0
    t0      = time.time()
    tokens_run = 0

    for subset in SUBSETS:
        if writer.total_tokens >= TARGET:
            break

        print(f"[{NAME}] Streaming subset: {subset}")
        try:
            ds = load_dataset(
                "HuggingFaceTB/cosmopedia",
                name=subset,
                split="train",
                streaming=True,
            )
        except Exception as e:
            print(f"[{NAME}] Failed to load {subset}: {e}. Skipping.")
            continue

        docs_buf  = []
        doc_count = 0

        def flush_batch():
            nonlocal tokens_run, skipped
            encodings = tok.encode_batch(docs_buf, add_special_tokens=False)
            for enc in encodings:
                tokens = [bos] + enc.ids + [eos]
                if skipped < to_skip:
                    skipped += len(tokens)
                    continue
                writer.add(tokens)
                tokens_run += len(tokens)
            docs_buf.clear()

        for row in ds:
            text = (row.get("text") or "").strip()
            if not text:
                continue
            docs_buf.append(text)
            doc_count += 1

            if len(docs_buf) >= ENCODE_BATCH:
                flush_batch()
                if doc_count % 50_000 == 0:
                    progress(NAME, writer.total_tokens, TARGET, t0, tokens_run)
                if writer.total_tokens >= TARGET:
                    break

        if docs_buf:
            flush_batch()

    writer.close()

if __name__ == "__main__":
    main()
