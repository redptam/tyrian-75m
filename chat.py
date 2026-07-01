"""
Quick inference from a checkpoint.

Usage:
    python3 chat.py --ckpt /media/training/tyrian/checkpoints/step_00001000.pt
    python3 chat.py --ckpt /media/training/tyrian/checkpoints/step_00001000.pt --prompt "The capital of France is"
"""

import argparse
import torch
from tokenizers import Tokenizer
from model import ModelConfig, TyrianLM

TOKENIZER_PATH = "tokenizer/tokenizer.json"


def load_model(ckpt_path: str, device: torch.device) -> TyrianLM:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config_dict = ckpt.get("config", {})
    config = ModelConfig(**{k: v for k, v in config_dict.items()
                            if hasattr(ModelConfig, k) and not callable(getattr(ModelConfig, k))})
    model = TyrianLM(config).to(device, dtype=torch.bfloat16)
    raw_state = ckpt["model"]
    # torch.compile saves keys with '_orig_mod.' prefix — strip it
    if any(k.startswith("_orig_mod.") for k in raw_state):
        raw_state = {k.removeprefix("_orig_mod."): v for k, v in raw_state.items()}
    model.load_state_dict(raw_state)
    model.eval()
    step = ckpt.get("step", "?")
    tokens = ckpt.get("tokens")
    tok_str = f", {tokens / 1e9:.2f}B tokens trained" if tokens else ""
    print(f"Loaded checkpoint: step {step}{tok_str}")
    return model


def generate(model, tokenizer, prompt: str, device, max_new_tokens=200, temperature=0.8, top_k=50) -> str:
    ids = tokenizer.encode(prompt).ids
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    im_end = tokenizer.token_to_id("<|im_end|>")
    eos     = tokenizer.token_to_id("<eos>")
    stop    = tuple(t for t in (im_end, eos) if t is not None)
    with torch.no_grad():
        out = model.generate(input_ids, max_new_tokens=max_new_tokens,
                             temperature=temperature, top_k=top_k,
                             stop_token_ids=stop)
    # Decode only the newly generated tokens, strip stop token if present
    new_ids = out[0, len(ids):].tolist()
    if new_ids and new_ids[-1] in stop:
        new_ids = new_ids[:-1]
    return tokenizer.decode(new_ids)


def main():
    p = argparse.ArgumentParser()
    SFT_CKPT     = "/media/training/tyrian/sft/checkpoints/sft_final.pt"
    PRETRAIN_CKPT = "/home/redptam/tyrian/checkpoints/final.pt"
    import os
    default_ckpt = SFT_CKPT if os.path.exists(SFT_CKPT) else PRETRAIN_CKPT
    p.add_argument("--ckpt", default=default_ckpt)
    p.add_argument("--prompt", default=None)
    p.add_argument("--max_new_tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=50)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = Tokenizer.from_file(TOKENIZER_PATH)
    model = load_model(args.ckpt, device)

    if args.prompt:
        print(f"\n--- Prompt ---\n{args.prompt}")
        print(f"\n--- Output ---")
        print(generate(model, tokenizer, args.prompt, device,
                       args.max_new_tokens, args.temperature, args.top_k))
        return

    # Interactive mode
    print("\nInteractive mode — type a prompt, empty line to quit.\n")
    while True:
        try:
            prompt = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not prompt:
            break
        print(generate(model, tokenizer, prompt, device,
                       args.max_new_tokens, args.temperature, args.top_k))
        print()


if __name__ == "__main__":
    main()
