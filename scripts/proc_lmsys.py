"""
Process LMSYS-Chat-1M → tokenized shards (ChatML format).
Target: 0.72B tokens.  English conversations only.

Note: lmsys/lmsys-chat-1m may require HuggingFace login.

Run: python3 scripts/proc_lmsys.py
"""

import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))

from tokenizers import Tokenizer
from datasets import load_dataset
from scripts.shard_writer import ShardWriter, TOKENIZER_PATH, progress, make_chatml_text, is_english, ENCODE_BATCH

NAME   = "lmsys"
TARGET = 720_000_000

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

        print(f"[{NAME}] Streaming lmsys/lmsys-chat-1m...")
        try:
            ds = load_dataset("lmsys/lmsys-chat-1m", split="train", streaming=True)
        except Exception as e:
            print(f"[{NAME}] ERROR: {e}")
            print(f"[{NAME}] Accept terms at huggingface.co/datasets/lmsys/lmsys-chat-1m")
            return

        for row in ds:
            lang = (row.get("language") or "")
            if lang and lang != "English":
                continue

            conversation = row.get("conversation") or []
            if not conversation:
                continue

            normalised = []
            for msg in conversation:
                role    = (msg.get("role") or msg.get("from") or "user").lower()
                content = (msg.get("content") or msg.get("value") or "").strip()
                if role in ("human", "user"):
                    role = "user"
                else:
                    role = "assistant"
                normalised.append({"role": role, "content": content})

            text = make_chatml_text(normalised)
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

                if doc_count % 20_000 == 0:
                    progress(NAME, writer.total_tokens, TARGET, t0, tokens_run)
                if writer.total_tokens >= TARGET:
                    break

        if docs_buf:
            encodings = tok.encode_batch(docs_buf, add_special_tokens=False)
            for enc in encodings:
                writer.add(enc.ids)
                tokens_run += len(enc.ids)
            docs_buf.clear()

        if epoch >= 3:
            break

    writer.close()

if __name__ == "__main__":
    main()
