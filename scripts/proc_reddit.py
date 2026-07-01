"""
Process OpenWebText → tokenized shards.
Target: 0.9B tokens.

OpenWebText is curated from highly-upvoted Reddit links — high quality,
English-only, ungated. ~8B tokens available so no epochs needed.

Run: python3 scripts/proc_reddit.py
"""

import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))

from tokenizers import Tokenizer
from datasets import load_dataset
from scripts.shard_writer import ShardWriter, TOKENIZER_PATH, progress, ENCODE_BATCH

NAME   = "reddit"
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

    print(f"[{NAME}] Streaming Skylion007/openwebtext...")
    ds = load_dataset("Skylion007/openwebtext", split="train", streaming=True)

    t0         = time.time()
    tokens_run = 0
    docs_buf   = []
    doc_count  = 0

    for row in ds:
        text = (row.get("text") or "").strip()
        if len(text) < 100:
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

    writer.close()

if __name__ == "__main__":
    main()
