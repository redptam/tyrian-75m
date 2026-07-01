"""
Process StackExchange Q&A → tokenized shards.
Target: 2.16B tokens.

Uses HuggingFaceH4/stack-exchange-preferences which has questions with
multiple answers ranked by community votes.  We keep the top-voted answer.

Run: python3 scripts/proc_stackexchange.py
"""

import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))

from tokenizers import Tokenizer
from datasets import load_dataset
from scripts.shard_writer import ShardWriter, TOKENIZER_PATH, progress, ENCODE_BATCH

NAME   = "stackexchange"
TARGET = 2_160_000_000

def format_qa(row: dict) -> str:
    question = (row.get("question") or "").strip()
    answers  = row.get("answers") or []

    # answers is a list of dicts with 'answer_body' and 'pm_score'
    if not answers:
        return ""
    best = max(answers, key=lambda a: a.get("pm_score", 0))
    answer = (best.get("text") or best.get("answer_body") or "").strip()

    if not question or not answer:
        return ""
    return f"Question: {question}\n\nAnswer: {answer}"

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

    print(f"[{NAME}] Streaming HuggingFaceH4/stack-exchange-preferences...")
    ds = load_dataset(
        "HuggingFaceH4/stack-exchange-preferences",
        split="train",
        streaming=True,
    )

    t0         = time.time()
    tokens_run = 0
    docs_buf   = []
    doc_count  = 0

    for row in ds:
        text = format_qa(row)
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

            if doc_count % 20_000 == 0:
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
