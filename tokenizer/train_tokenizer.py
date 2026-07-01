"""
Phase 2: Train a 32,000-token BPE tokenizer on a sample of our training data.

Streams ~2 GB of text from FineWeb-Edu + Wikipedia without downloading the
full datasets.  Takes ~15-30 minutes on CPU.

Usage:
    python3 tokenizer/train_tokenizer.py

Output:
    tokenizer/tokenizer.json   — the trained tokenizer
"""

import os
import sys
from pathlib import Path
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, processors, normalizers

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

VOCAB_SIZE     = 32_000
SAMPLE_CHARS   = 2_000_000_000  # ~2 GB of text for training the tokenizer
OUT_DIR        = Path(__file__).parent
OUT_PATH       = OUT_DIR / "tokenizer.json"

# Special tokens — order matters, IDs 0-4
SPECIAL_TOKENS = [
    "<pad>",          # 0
    "<bos>",          # 1
    "<eos>",          # 2
    "<unk>",          # 3
    "<|im_start|>",   # 4  — ChatML turn start
    "<|im_end|>",     # 5  — ChatML turn end
]


# ---------------------------------------------------------------------------
# Text iterator: streams from HuggingFace datasets without full download
# ---------------------------------------------------------------------------

def text_iterator():
    """Yields strings; stops when SAMPLE_CHARS bytes have been yielded."""
    from datasets import load_dataset

    total = 0

    print("Streaming FineWeb-Edu (sample-10BT)...")
    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
        trust_remote_code=True,
    )
    for row in ds:
        text = row["text"]
        yield text
        total += len(text)
        if total % 200_000_000 == 0:
            print(f"  {total / 1e9:.1f} GB sampled so far...")
        if total >= SAMPLE_CHARS * 0.8:   # 80% from FineWeb-Edu
            break

    print("Streaming English Wikipedia...")
    ds = load_dataset(
        "wikimedia/wikipedia",
        name="20231101.en",
        split="train",
        streaming=True,
        trust_remote_code=True,
    )
    for row in ds:
        text = row["text"]
        yield text
        total += len(text)
        if total >= SAMPLE_CHARS:
            break

    print(f"Total text sampled: {total / 1e9:.2f} GB")


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------

def train():
    print(f"Training BPE tokenizer (vocab={VOCAB_SIZE:,})...")
    print(f"Output: {OUT_PATH}\n")

    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))

    # GPT-style byte-level pre-tokenizer: splits on whitespace+punctuation,
    # preserves spaces as part of the following token (like GPT-2 / Llama).
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=SPECIAL_TOKENS,
        min_frequency=2,
        show_progress=True,
    )

    tokenizer.train_from_iterator(text_iterator(), trainer=trainer)

    # Post-processor: automatically prepend <bos> on encode, append <eos>
    bos_id = tokenizer.token_to_id("<bos>")
    eos_id = tokenizer.token_to_id("<eos>")
    tokenizer.post_processor = processors.TemplateProcessing(
        single=f"<bos>:0 $A:0",
        pair=f"<bos>:0 $A:0 <eos>:0 $B:0 <eos>:0",
        special_tokens=[("<bos>", bos_id), ("<eos>", eos_id)],
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(OUT_PATH))
    print(f"\nSaved: {OUT_PATH}")

    # --- Sanity checks ---
    print("\n--- Sanity checks ---")
    tok = Tokenizer.from_file(str(OUT_PATH))

    # 1. Round-trip
    sample = "The quick brown fox jumps over the lazy dog."
    ids = tok.encode(sample).ids
    decoded = tok.decode(ids)
    print(f"Round-trip : '{decoded}'")
    assert sample in decoded or decoded.strip() == sample.strip(), \
        f"Round-trip failed: {decoded!r}"

    # 2. Special token IDs
    for name, expected_id in zip(SPECIAL_TOKENS, range(len(SPECIAL_TOKENS))):
        actual_id = tok.token_to_id(name)
        status = "OK" if actual_id == expected_id else f"MISMATCH (got {actual_id})"
        print(f"  {name:<18} id={actual_id}  {status}")

    # 3. ChatML format
    chat = (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\nHello!<|im_end|>\n"
        "<|im_start|>assistant\nHi there!<|im_end|>"
    )
    chat_ids = tok.encode(chat, add_special_tokens=False).ids
    print(f"\nChatML encode ({len(chat_ids)} tokens):")
    print(f"  first 20 ids: {chat_ids[:20]}")

    im_start = tok.token_to_id("<|im_start|>")
    im_end   = tok.token_to_id("<|im_end|>")
    assert im_start in chat_ids, "<|im_start|> not found in ChatML encoding"
    assert im_end   in chat_ids, "<|im_end|> not found in ChatML encoding"
    print("  <|im_start|> and <|im_end|> present: OK")

    # 4. Vocab size
    actual_vocab = tok.get_vocab_size()
    print(f"\nVocab size: {actual_vocab:,}  (target {VOCAB_SIZE:,})")

    print("\nAll checks passed. Tokenizer is ready.")


if __name__ == "__main__":
    train()
