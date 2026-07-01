"""
Benchmark runner for TyrianLM.

Evaluates on standard LLM benchmarks using log-likelihood scoring:
for each multiple-choice question, score every answer completion and
pick the one the model assigns highest probability.

Benchmarks:
  hellaswag   — commonsense sentence completion (4-way, 10K examples)
  piqa        — physical intuition (2-way, 1.8K val examples)
  arc_easy    — elementary science questions (4-way, 2.4K examples)
  arc_challenge — harder science questions (4-way, 1.2K examples)
  winogrande  — pronoun/commonsense resolution (2-way, 1.3K val examples)

Usage:
  python3 benchmark.py                         # all benchmarks
  python3 benchmark.py --tasks hellaswag piqa  # specific ones
  python3 benchmark.py --ckpt path/to/ckpt.pt
  python3 benchmark.py --limit 500             # quick run, first N examples
"""

import argparse, math, time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from tokenizers import Tokenizer

from model import ModelConfig, TyrianLM

TOKENIZER_PATH = "tokenizer/tokenizer.json"
DEFAULT_CKPT   = "/media/training/tyrian/sft/checkpoints/sft_final.pt"

ALL_TASKS = ["hellaswag", "piqa", "arc_easy", "arc_challenge", "winogrande"]


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(ckpt_path: str, device: torch.device) -> TyrianLM:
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
    return model, config


# ---------------------------------------------------------------------------
# Core scoring: log-likelihood of completions given a context
# ---------------------------------------------------------------------------

@torch.no_grad()
def score_choices(
    model: TyrianLM,
    context_ids: list[int],
    choices_ids: list[list[int]],
    device: torch.device,
) -> list[float]:
    """
    For each choice, compute mean log-prob of the choice tokens given context.
    Returns a list of scores (higher = model prefers that choice).

    All choices for one example are batched into a single forward pass.
    """
    max_len = model.config.max_seq_len
    B = len(choices_ids)

    # Build full sequences and truncate from the left if necessary
    seqs = [context_ids + c for c in choices_ids]
    T    = min(max(len(s) for s in seqs), max_len)

    input_ids = torch.zeros(B, T, dtype=torch.long, device=device)
    for i, seq in enumerate(seqs):
        seq = seq[-T:]                        # truncate from left
        input_ids[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits, _ = model(input_ids)          # (B, T, vocab)

    log_probs = F.log_softmax(logits, dim=-1) # (B, T, vocab)

    scores = []
    for i, (seq, choice) in enumerate(zip(seqs, choices_ids)):
        seq_t    = seq[-T:]                   # possibly truncated
        ctx_t    = len(seq_t) - len(choice)   # effective context length after truncation
        ctx_t    = max(ctx_t, 1)

        score, n = 0.0, 0
        for j, tok_id in enumerate(choice):
            pos = ctx_t - 1 + j              # logits[pos] predicts seq_t[ctx_t + j]
            if pos >= T or ctx_t + j >= len(seq_t):
                break
            score += log_probs[i, pos, tok_id].item()
            n     += 1

        scores.append(score / max(n, 1))     # length-normalised

    return scores


# ---------------------------------------------------------------------------
# Benchmark implementations
# ---------------------------------------------------------------------------

def encode(tok: Tokenizer, text: str) -> list[int]:
    return tok.encode(text, add_special_tokens=False).ids


def run_hellaswag(model, tok, device, limit):
    ds = load_dataset("Rowan/hellaswag", split="validation")
    correct, total = 0, 0

    for row in ds:
        if limit and total >= limit:
            break

        ctx      = row["ctx"]
        endings  = row["endings"]
        label    = int(row["label"])

        ctx_ids  = encode(tok, ctx)
        end_ids  = [encode(tok, " " + e) for e in endings]

        scores   = score_choices(model, ctx_ids, end_ids, device)
        pred     = scores.index(max(scores))
        correct += int(pred == label)
        total   += 1

    return correct / total, total


def run_piqa(model, tok, device, limit):
    ds = load_dataset("baber/piqa", split="validation")
    correct, total = 0, 0

    for row in ds:
        if limit and total >= limit:
            break

        goal    = row["goal"]
        sols    = [row["sol1"], row["sol2"]]
        label   = row["label"]

        ctx_ids = encode(tok, "Question: " + goal + "\nAnswer:")
        sol_ids = [encode(tok, " " + s) for s in sols]

        scores  = score_choices(model, ctx_ids, sol_ids, device)
        pred    = scores.index(max(scores))
        correct += int(pred == label)
        total  += 1

    return correct / total, total


def run_arc(model, tok, device, limit, difficulty="easy"):
    config  = "ARC-Easy" if difficulty == "easy" else "ARC-Challenge"
    ds      = load_dataset("allenai/ai2_arc", config, split="test")
    correct, total = 0, 0

    for row in ds:
        if limit and total >= limit:
            break

        question    = row["question"]
        texts       = row["choices"]["text"]
        labels      = row["choices"]["label"]          # ["A","B","C","D"] or similar
        answer_key  = row["answerKey"]

        # Find the gold index
        try:
            gold = labels.index(answer_key)
        except ValueError:
            # Sometimes answerKey is "1","2",... map to index
            try:
                gold = int(answer_key) - 1
            except (ValueError, IndexError):
                continue

        ctx_ids  = encode(tok, question)
        ch_ids   = [encode(tok, " " + t) for t in texts]

        scores   = score_choices(model, ctx_ids, ch_ids, device)
        pred     = scores.index(max(scores))
        correct += int(pred == gold)
        total   += 1

    return correct / total, total


def run_winogrande(model, tok, device, limit):
    ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
    correct, total = 0, 0

    for row in ds:
        if limit and total >= limit:
            break

        sentence = row["sentence"]
        options  = [row["option1"], row["option2"]]
        answer   = int(row["answer"]) - 1            # "1"/"2" → 0/1

        # Split on the blank; score each option as a completion of the prefix
        if "_" not in sentence:
            continue
        prefix, suffix = sentence.split("_", 1)

        ctx_ids  = encode(tok, prefix)
        comp_ids = [encode(tok, opt + suffix) for opt in options]

        scores   = score_choices(model, ctx_ids, comp_ids, device)
        pred     = scores.index(max(scores))
        correct += int(pred == answer)
        total   += 1

    return correct / total, total


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

TASK_FNS = {
    "hellaswag":     lambda m, t, d, lim: run_hellaswag(m, t, d, lim),
    "piqa":          lambda m, t, d, lim: run_piqa(m, t, d, lim),
    "arc_easy":      lambda m, t, d, lim: run_arc(m, t, d, lim, "easy"),
    "arc_challenge": lambda m, t, d, lim: run_arc(m, t, d, lim, "challenge"),
    "winogrande":    lambda m, t, d, lim: run_winogrande(m, t, d, lim),
}

# Random-chance baseline for each task
RANDOM_BASELINE = {
    "hellaswag":     0.25,
    "piqa":          0.50,
    "arc_easy":      0.25,
    "arc_challenge": 0.25,
    "winogrande":    0.50,
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt",   default=DEFAULT_CKPT)
    p.add_argument("--tasks",  nargs="+", default=ALL_TASKS, choices=ALL_TASKS)
    p.add_argument("--limit",  type=int, default=0,
                   help="Max examples per task (0 = full dataset)")
    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Device : {device}")
    print(f"Loading: {args.ckpt}")
    model, config = load_model(args.ckpt, device)
    tok = Tokenizer.from_file(TOKENIZER_PATH)

    tokens = config.__dict__.get("tokens", "?")
    print(f"Model  : {model.count_unique_params():,} params")
    print()

    results = {}
    for task in args.tasks:
        t0  = time.time()
        acc, n = TASK_FNS[task](model, tok, device, args.limit)
        elapsed = time.time() - t0
        results[task] = acc
        random_bl = RANDOM_BASELINE[task]
        above     = acc - random_bl
        print(f"{task:<20} {acc*100:5.1f}%  "
              f"(+{above*100:.1f}% vs random {random_bl*100:.0f}%)  "
              f"n={n}  {elapsed:.0f}s")

    print()
    print(f"{'Task':<20} {'Score':>7}  {'Random':>7}  {'Delta':>7}")
    print("-" * 50)
    for task, acc in results.items():
        bl = RANDOM_BASELINE[task]
        print(f"{task:<20} {acc*100:6.1f}%  {bl*100:6.0f}%  {(acc-bl)*100:+6.1f}%")
    mean = sum(results.values()) / len(results)
    print(f"\n{'Average':<20} {mean*100:6.1f}%")


if __name__ == "__main__":
    main()
