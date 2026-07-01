"""
Process OpenAssistant OASST2 → tokenized shards (ChatML format).
Target: 0.36B tokens.

OASST2 is a conversation tree.  We reconstruct full conversations by following
rank=0 children from each root, giving the highest-rated response at each turn.

Run: python3 scripts/proc_oasst2.py
"""

import sys, time
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))

from tokenizers import Tokenizer
from datasets import load_dataset
from scripts.shard_writer import ShardWriter, TOKENIZER_PATH, progress, make_chatml_text, ENCODE_BATCH

NAME   = "oasst2"
TARGET = 360_000_000

def build_conversations(rows):
    """
    Reconstruct full conversation paths from OASST2 message tree.
    Yields lists of {role, content} dicts.
    """
    # Build id → row and parent → children maps
    by_id      = {}
    children   = defaultdict(list)

    for row in rows:
        mid = row["message_id"]
        by_id[mid] = row
        if row["parent_id"]:
            children[row["parent_id"]].append(row)

    # For each parent, sort children by rank (lower = better)
    for mid in children:
        children[mid].sort(key=lambda r: r.get("rank") or 99)

    def walk(msg_id, path):
        row = by_id.get(msg_id)
        if not row:
            return
        role    = "user" if row["role"] == "prompter" else "assistant"
        content = (row.get("text") or "").strip()
        if not content:
            return
        path.append({"role": role, "content": content})

        kids = children.get(msg_id, [])
        if kids:
            # Only follow the top-ranked child
            yield from walk(kids[0]["message_id"], path)
        else:
            yield list(path)
        path.pop()

    # Find roots (no parent)
    roots = [r for r in by_id.values() if not r["parent_id"]]
    for root in roots:
        # English only
        if (root.get("lang") or "en") != "en":
            continue
        path = []
        yield from walk(root["message_id"], path)

def main():
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    writer = ShardWriter(NAME)

    if writer.total_tokens >= TARGET:
        print(f"[{NAME}] Already at target. Skipping.")
        return

    to_skip = writer.tokens_on_disk
    skipped = 0

    print(f"[{NAME}] Loading OpenAssistant/oasst2 (full load for tree reconstruction)...")
    # OASST2 is small (~161K messages) so full load is fine
    ds    = load_dataset("OpenAssistant/oasst2", split="train+validation")
    rows  = list(ds)

    print(f"[{NAME}] Reconstructing conversation trees from {len(rows):,} messages...")
    convos = list(build_conversations(rows))
    print(f"[{NAME}] Extracted {len(convos):,} conversations")

    t0         = time.time()
    tokens_run = 0
    docs_buf   = []
    doc_count  = 0
    epoch      = 0

    while writer.total_tokens < TARGET:
        epoch += 1
        if epoch > 1:
            print(f"[{NAME}] Epoch {epoch}...")
        for conv in convos:
            text = make_chatml_text(conv)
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

                if doc_count % 5_000 == 0:
                    progress(NAME, writer.total_tokens, TARGET, t0, tokens_run)
                if writer.total_tokens >= TARGET:
                    break

        if epoch >= 20:
            break

    if docs_buf:
        encodings = tok.encode_batch(docs_buf, add_special_tokens=False)
        for enc in encodings:
            writer.add(enc.ids)
        docs_buf.clear()

    writer.close()

if __name__ == "__main__":
    main()
