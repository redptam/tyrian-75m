"""
Process WildChat-1M → tokenized shards (ChatML format).
Target: 0.72B tokens.  English conversations only.

Note: allenai/WildChat-1M requires accepting the dataset terms on HuggingFace.
If you get a 401/403, run:  huggingface-cli login
then accept the terms at https://huggingface.co/datasets/allenai/WildChat-1M

Run: python3 scripts/proc_wildchat.py
"""

import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))

from tokenizers import Tokenizer
from datasets import load_dataset
from scripts.shard_writer import ShardWriter, TOKENIZER_PATH, progress, make_chatml_text, is_english, ENCODE_BATCH

NAME   = "wildchat"
TARGET = 720_000_000

def main():
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    writer = ShardWriter(NAME)

    if writer.total_tokens >= TARGET:
        print(f"[{NAME}] Already at target. Skipping.")
        return

    to_skip = writer.tokens_on_disk
    skipped = 0

    print(f"[{NAME}] Streaming allenai/WildChat-1M...")
    try:
        ds = load_dataset("allenai/WildChat-1M", split="train", streaming=True)
    except Exception as e:
        print(f"[{NAME}] ERROR loading dataset: {e}")
        print(f"[{NAME}] You may need to accept terms at huggingface.co/datasets/allenai/WildChat-1M")
        print(f"[{NAME}] Then run: huggingface-cli login")
        return

    t0         = time.time()
    tokens_run = 0
    docs_buf   = []
    doc_count  = 0

    for row in ds:
        conversation = row.get("conversation") or []
        if not conversation:
            continue

        # Filter for English
        first_content = (conversation[0].get("content") or "")
        if not is_english(first_content):
            continue

        # Some WildChat conversations have 'toxic' flag
        if row.get("toxic", False):
            continue

        text = make_chatml_text(conversation)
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

    writer.close()

if __name__ == "__main__":
    main()
