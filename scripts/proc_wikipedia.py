"""
Process English Wikipedia → tokenized shards.
Target: 0.9B tokens from the 2023-11 dump.

Run: python3 scripts/proc_wikipedia.py
"""

import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))

from tokenizers import Tokenizer
from datasets import load_dataset
from scripts.shard_writer import ShardWriter, TOKENIZER_PATH, progress, ENCODE_BATCH

NAME   = "wikipedia"
TARGET = 900_000_000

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

    print(f"[{NAME}] Streaming wikimedia/wikipedia (20231101.en)...")
    ds = load_dataset(
        "wikimedia/wikipedia",
        name="20231101.en",
        split="train",
        streaming=True,
    )

    t0         = time.time()
    tokens_run = 0
    docs_buf   = []
    doc_count  = 0
    epoch      = 0

    # Wikipedia is small (~6.7M articles, ~4B tokens); loop multiple times if needed
    while writer.total_tokens < TARGET:
        epoch += 1
        if epoch > 1:
            print(f"[{NAME}] Starting epoch {epoch} (need more tokens)...")

        for row in ds:
            text = (row.get("text") or "").strip()
            if not text:
                continue
            docs_buf.append(text)
            doc_count += 1

            if len(docs_buf) >= ENCODE_BATCH:
                encodings = tok.encode_batch(docs_buf, add_special_tokens=False)
                for enc in encodings:
                    tokens = [bos] + enc.ids + [eos]
                    if skipped < to_skip:
                        skipped += len(tokens)
                        continue
                    writer.add(tokens)
                    tokens_run += len(tokens)
                docs_buf.clear()

                if doc_count % 50_000 == 0:
                    progress(NAME, writer.total_tokens, TARGET, t0, tokens_run)
                if writer.total_tokens >= TARGET:
                    break

        if docs_buf:
            encodings = tok.encode_batch(docs_buf, add_special_tokens=False)
            for enc in encodings:
                tokens = [bos] + enc.ids + [eos]
                writer.add(tokens)
                tokens_run += len(tokens)
            docs_buf.clear()

        if epoch >= 5:  # safety cap
            break

    writer.close()

if __name__ == "__main__":
    main()
