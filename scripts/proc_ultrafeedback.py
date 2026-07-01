"""
Process UltraFeedback (synthetic contrastive) → tokenized shards (ChatML format).
Target: 0.54B tokens.

Uses HuggingFaceH4/ultrafeedback_binarized which has chosen/rejected pairs.
We use only the 'chosen' response — highest-rated answer to each prompt.

Run: python3 scripts/proc_ultrafeedback.py
"""

import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))

from tokenizers import Tokenizer
from datasets import load_dataset
from scripts.shard_writer import ShardWriter, TOKENIZER_PATH, progress, make_chatml_text, ENCODE_BATCH

NAME   = "ultrafeedback"
TARGET = 540_000_000

def main():
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    writer = ShardWriter(NAME)

    if writer.total_tokens >= TARGET:
        print(f"[{NAME}] Already at target. Skipping.")
        return

    to_skip = writer.tokens_on_disk
    skipped = 0

    t0         = time.time()
    tokens_run = 0
    docs_buf   = []
    doc_count  = 0
    epoch      = 0

    while writer.total_tokens < TARGET:
        epoch += 1
        if epoch > 1:
            print(f"[{NAME}] Epoch {epoch}...")

        print(f"[{NAME}] Streaming HuggingFaceH4/ultrafeedback_binarized (train_prefs)...")
        ds = load_dataset(
            "HuggingFaceH4/ultrafeedback_binarized",
            split="train_prefs",
            streaming=True,
        )

        for row in ds:
            chosen = row.get("chosen") or []
            if not chosen:
                continue

            text = make_chatml_text(chosen)
            if not text.strip():
                continue

            docs_buf.append(text)
            doc_count += 1

            if len(docs_buf) >= ENCODE_BATCH:
                encodings = tok.encode_batch(docs_buf, add_special_tokens=False)
                for enc in encodings:
                    tokens = enc.ids
                    if skipped < to_skip:
                        skipped += len(tokens)
                        continue
                    writer.add(tokens)
                    tokens_run += len(tokens)
                docs_buf.clear()

                if doc_count % 10_000 == 0:
                    progress(NAME, writer.total_tokens, TARGET, t0, tokens_run)
                if writer.total_tokens >= TARGET:
                    break

        if docs_buf:
            encodings = tok.encode_batch(docs_buf, add_special_tokens=False)
            for enc in encodings:
                writer.add(enc.ids)
                tokens_run += len(enc.ids)
            docs_buf.clear()

        if epoch >= 25:
            break

    writer.close()

if __name__ == "__main__":
    main()
