"""
Process FineWeb-Edu → tokenized shards.
Target: 7.2B tokens from the sample-100BT subset.

Run: python3 scripts/proc_fineweb.py
"""

import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))

from tokenizers import Tokenizer
from datasets import load_dataset
from scripts.shard_writer import ShardWriter, TOKENIZER_PATH, progress, ENCODE_BATCH

NAME   = "fineweb"
TARGET = 7_200_000_000

def main():
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    bos = tok.token_to_id("<bos>")
    eos = tok.token_to_id("<eos>")

    writer = ShardWriter(NAME)

    if writer.total_tokens >= TARGET:
        print(f"[{NAME}] Already at target ({writer.total_tokens / 1e9:.2f}B). Skipping.")
        return

    to_skip = writer.tokens_on_disk  # tokens already written in complete shards
    skipped = 0

    print(f"[{NAME}] Streaming HuggingFaceFW/fineweb-edu (sample-100BT)...")
    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-100BT",
        split="train",
        streaming=True,
    )

    t0          = time.time()
    tokens_run  = 0
    docs_buf    = []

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

    doc_count = 0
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
