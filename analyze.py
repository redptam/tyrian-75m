"""
Post-training analysis of TyrianLM.
  - Perplexity on val shards
  - Generation quality on diverse prompts
  - Basic capability probes

Run: python3 analyze.py [--ckpt path/to/checkpoint.pt]
"""

import argparse, math, time
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from model import ModelConfig, TyrianLM
from data_loader import TokenDataLoader

TOKENIZER_PATH  = "tokenizer/tokenizer.json"
SHARD_DIR       = "/home/redptam/tyrian/data/shards"
DEFAULT_CKPT    = "/home/redptam/tyrian/checkpoints/final.pt"


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------

def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config_dict = ckpt.get("config", {})
    config = ModelConfig(**{k: v for k, v in config_dict.items()
                            if hasattr(ModelConfig, k) and not callable(getattr(ModelConfig, k))})
    model = TyrianLM(config).to(device, dtype=torch.bfloat16)
    state = ckpt["model"]
    if any(k.startswith("_orig_mod.") for k in state):
        state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()
    step   = ckpt.get("step", "?")
    tokens = ckpt.get("tokens", 0)
    print(f"Checkpoint: step {step}  ({tokens/1e9:.2f}B tokens trained)")
    print(f"Params: {model.count_unique_params():,}")
    return model, config


# ---------------------------------------------------------------------------
# Perplexity
# ---------------------------------------------------------------------------

@torch.no_grad()
def measure_perplexity(model, device, n_batches=200, batch_size=8, seq_len=2048):
    loader = TokenDataLoader(
        shard_dir  = SHARD_DIR,
        split      = "val",
        seq_len    = seq_len,
        batch_size = batch_size,
        rank       = 0,
        world_size = 1,
        seed       = 0,
    )

    total_loss  = 0.0
    total_toks  = 0
    t0 = time.time()

    for i, (x, y) in enumerate(loader):
        if i >= n_batches:
            break
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, _ = model(x)
        # compute token-level NLL manually so we can count exact tokens
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            y.view(-1),
            reduction="sum",
        )
        total_loss += loss.item()
        total_toks += y.numel()

    avg_nll = total_loss / total_toks
    ppl     = math.exp(avg_nll)
    elapsed = time.time() - t0
    print(f"\n--- Perplexity ({n_batches} val batches, {total_toks/1e6:.1f}M tokens) ---")
    print(f"  NLL:         {avg_nll:.4f}")
    print(f"  Perplexity:  {ppl:.2f}")
    print(f"  Time:        {elapsed:.1f}s")
    return ppl


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def gen(model, tokenizer, prompt, device, max_new=150, temp=0.8, top_k=50):
    ids = tokenizer.encode(prompt).ids
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model.generate(inp, max_new_tokens=max_new, temperature=temp, top_k=top_k)
    full = tokenizer.decode(out[0].tolist())
    # strip the prompt prefix so we only show new tokens
    prompt_decoded = tokenizer.decode(ids)
    if full.startswith(prompt_decoded):
        full = full[len(prompt_decoded):]
    return full.strip()


def run_generation_probes(model, tokenizer, device):
    prompts = [
        # Factual / world knowledge
        ("Factual",       "The capital of France is"),
        ("Factual",       "The speed of light is approximately"),
        ("Factual",       "Water boils at 100 degrees"),
        # Arithmetic / reasoning (known weakness of small LMs)
        ("Arithmetic",    "2 + 2 equals"),
        ("Arithmetic",    "The square root of 144 is"),
        # Language continuation
        ("Continuation",  "Once upon a time, in a land far away,"),
        ("Continuation",  "The quick brown fox"),
        # Code (StackExchange in training data)
        ("Code",          "def fibonacci(n):\n    \"\"\"Return the nth Fibonacci number.\"\"\"\n"),
        # Chat format (ChatML in training data)
        ("Chat",          "<|im_start|>user\nWhat is machine learning?<|im_end|>\n<|im_start|>assistant\n"),
        # Instruction following
        ("Instruction",   "List three benefits of exercise:\n1."),
    ]

    print("\n--- Generation probes ---")
    for category, prompt in prompts:
        output = gen(model, tokenizer, prompt, device)
        print(f"\n[{category}]")
        print(f"  Prompt:  {repr(prompt[:80])}")
        print(f"  Output:  {repr(output[:200])}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt",      default=DEFAULT_CKPT)
    p.add_argument("--val_batches", type=int, default=200)
    p.add_argument("--no_ppl",    action="store_true")
    p.add_argument("--no_gen",    action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model, config = load_model(args.ckpt, device)
    tokenizer     = Tokenizer.from_file(TOKENIZER_PATH)

    if not args.no_ppl:
        measure_perplexity(model, device, n_batches=args.val_batches)

    if not args.no_gen:
        run_generation_probes(model, tokenizer, device)


if __name__ == "__main__":
    main()
