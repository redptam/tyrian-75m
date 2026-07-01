"""
Tyrian LM pre-training script.

Launch with torchrun:
    torchrun --nproc_per_node=2 train.py

Resume from latest checkpoint:
    torchrun --nproc_per_node=2 train.py --resume

Single GPU (for testing):
    torchrun --nproc_per_node=1 train.py --micro_batch 4
"""

import os
import sys
import math
import time
import json
import argparse
import contextlib
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from model import ModelConfig, TyrianLM
from data_loader import TokenDataLoader
from lr_schedule import get_lr

# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()

    # Batch / sequence
    p.add_argument("--batch_tokens",   type=int,   default=524_288,
                   help="Effective tokens per optimizer step (512K)")
    p.add_argument("--micro_batch",    type=int,   default=8,
                   help="Sequences per GPU per micro-step")
    p.add_argument("--seq_len",        type=int,   default=2048)

    # Optimiser
    p.add_argument("--max_lr",         type=float, default=3e-4)
    p.add_argument("--min_lr",         type=float, default=3e-5)
    p.add_argument("--warmup_steps",   type=int,   default=2_000)
    p.add_argument("--weight_decay",   type=float, default=0.1)
    p.add_argument("--grad_clip",      type=float, default=1.0)
    p.add_argument("--beta1",          type=float, default=0.9)
    p.add_argument("--beta2",          type=float, default=0.95)

    # Budget
    p.add_argument("--total_tokens",   type=int,   default=18_000_000_000)

    # Data / checkpointing
    p.add_argument("--shard_dir",      type=str,   default="/media/training/tyrian/data/shards")
    p.add_argument("--checkpoint_dir", type=str,   default="/media/training/tyrian/checkpoints")
    p.add_argument("--save_every",     type=int,   default=1_000)
    p.add_argument("--val_every",      type=int,   default=250)
    p.add_argument("--val_batches",    type=int,   default=50)
    p.add_argument("--log_every",      type=int,   default=10)

    # Misc
    p.add_argument("--resume",         action="store_true")
    p.add_argument("--compile",        action="store_true",
                   help="torch.compile() the model (~20% speedup, longer first-step)")
    p.add_argument("--wandb_project",  type=str,   default="tyrian")
    p.add_argument("--no_wandb",       action="store_true")
    p.add_argument("--seed",           type=int,   default=42)

    return p.parse_args()


# ---------------------------------------------------------------------------
# Optimiser: weight decay only on 2-D param tensors (weight matrices)
# RMSNorm scales (1-D) and embeddings (2-D but typically excluded) get 0 decay
# ---------------------------------------------------------------------------

def configure_optimizer(model, args):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() < 2 or "norm" in name:
            no_decay.append(p)
        else:
            decay.append(p)

    groups = [
        {"params": decay,    "weight_decay": args.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        groups,
        lr=args.max_lr,
        betas=(args.beta1, args.beta2),
        eps=1e-8,
        fused=True,          # fused AdamW kernel on CUDA — ~10% faster
    )


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def save_checkpoint(path: Path, model, optimizer, loader_state, step, tokens, args, config):
    raw = model.module if isinstance(model, DDP) else model
    # Unwrap torch.compile's OptimizedModule so checkpoint keys are clean
    if hasattr(raw, "_orig_mod"):
        raw = raw._orig_mod
    ckpt = {
        "step":         step,
        "tokens":       tokens,
        "model":        raw.state_dict(),
        "optimizer":    optimizer.state_dict(),
        "loader":       loader_state,
        "args":         vars(args),
        "config":       vars(config),
    }
    tmp = path.with_suffix(".tmp")
    torch.save(ckpt, tmp)
    tmp.rename(path)


def load_checkpoint(path: Path, model, optimizer):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    raw  = model.module if isinstance(model, DDP) else model
    if hasattr(raw, "_orig_mod"):
        raw = raw._orig_mod
    state = ckpt["model"]
    if any(k.startswith("_orig_mod.") for k in state):
        state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    raw.load_state_dict(state)
    optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt["step"], ckpt["tokens"], ckpt.get("loader", {})


def latest_checkpoint(ckpt_dir: Path):
    ckpts = sorted(ckpt_dir.glob("step_*.pt"))
    return ckpts[-1] if ckpts else None


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

@torch.no_grad()
def estimate_val_loss(model, val_loader, val_batches, device) -> float:
    model.eval()
    losses = []
    for i, (x, y) in enumerate(val_loader):
        if i >= val_batches:
            break
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses) if losses else float("nan")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # --- DDP init ---
    dist.init_process_group(backend="nccl")
    rank       = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    device     = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    is_master  = (rank == 0)

    torch.manual_seed(args.seed + rank)

    # --- Gradient accumulation ---
    tokens_per_step = args.micro_batch * args.seq_len * world_size
    grad_accum      = args.batch_tokens // tokens_per_step
    assert grad_accum >= 1, f"batch_tokens too small: {args.batch_tokens} < {tokens_per_step}"
    total_steps = args.total_tokens // args.batch_tokens

    if is_master:
        print(f"\n{'='*60}")
        print(f"  Tyrian pre-training")
        print(f"  world_size={world_size}  micro_batch={args.micro_batch}  seq_len={args.seq_len}")
        print(f"  grad_accum={grad_accum}  effective_batch={args.batch_tokens/1e3:.0f}K tokens")
        print(f"  total_steps={total_steps:,}  target={args.total_tokens/1e9:.0f}B tokens")
        print(f"{'='*60}\n")

    # --- Model ---
    config = ModelConfig()
    model  = TyrianLM(config).to(device, dtype=torch.bfloat16)

    if args.compile:
        model = torch.compile(model)

    model = DDP(model, device_ids=[local_rank])

    # --- Optimiser ---
    optimizer = configure_optimizer(model, args)

    # --- Data loaders ---
    train_loader = TokenDataLoader(
        shard_dir  = args.shard_dir,
        split      = "train",
        seq_len    = args.seq_len,
        batch_size = args.micro_batch,
        rank       = rank,
        world_size = world_size,
        seed       = args.seed,
    )
    val_loader = TokenDataLoader(
        shard_dir  = args.shard_dir,
        split      = "val",
        seq_len    = args.seq_len,
        batch_size = args.micro_batch,
        rank       = rank,
        world_size = world_size,
        seed       = args.seed,
    )

    # --- Resume ---
    start_step     = 0
    tokens_trained = 0
    ckpt_dir       = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if args.resume:
        ckpt_path = latest_checkpoint(ckpt_dir)
        if ckpt_path:
            if is_master:
                print(f"Resuming from {ckpt_path}")
            start_step, tokens_trained, loader_state = load_checkpoint(ckpt_path, model, optimizer)
            train_loader.load_state_dict(loader_state)
            start_step += 1
        else:
            if is_master:
                print("No checkpoint found — starting from scratch.")

    # --- WandB (master only) ---
    wandb_run = None
    if is_master and not args.no_wandb:
        try:
            import wandb
            wandb_run = wandb.init(
                project = args.wandb_project,
                name    = f"tyrian-75M",
                config  = {**vars(args), **vars(config)},
                resume  = "allow",
            )
        except Exception as e:
            print(f"WandB init failed: {e}. Continuing without logging.")

    # --- Training loop ---
    model.train()
    optimizer.zero_grad()

    t_step  = time.time()
    t_start = time.time()

    train_iter = iter(train_loader)

    for step in range(start_step, total_steps + 1):

        # --- Learning rate ---
        lr = get_lr(step, args.warmup_steps, total_steps, args.max_lr, args.min_lr)
        for g in optimizer.param_groups:
            g["lr"] = lr

        # --- Gradient accumulation ---
        loss_accum = torch.tensor(0.0, device=device)

        for micro_step in range(grad_accum):
            x, y = next(train_iter)
            x, y = x.to(device), y.to(device)

            # Disable DDP gradient sync on all but the last micro-step
            sync_ctx = contextlib.nullcontext() if micro_step == grad_accum - 1 \
                       else model.no_sync()

            with sync_ctx:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y)
                (loss / grad_accum).backward()

            loss_accum += loss.detach() / grad_accum

        # Average loss across all ranks for logging
        dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG)

        # --- Optimizer step ---
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        optimizer.zero_grad()

        tokens_trained += args.batch_tokens
        step_time       = time.time() - t_step
        t_step          = time.time()

        # --- Logging ---
        if is_master and step % args.log_every == 0:
            tok_per_sec = args.batch_tokens / step_time
            elapsed_h   = (time.time() - t_start) / 3600
            eta_h       = (total_steps - step) * step_time / 3600
            print(
                f"step {step:6d}/{total_steps}  "
                f"loss {loss_accum.item():.4f}  "
                f"lr {lr:.2e}  "
                f"norm {grad_norm:.2f}  "
                f"{tok_per_sec / 1e3:.0f}K tok/s  "
                f"elapsed {elapsed_h:.1f}h  ETA {eta_h:.1f}h",
                flush=True,
            )

            if wandb_run:
                wandb_run.log({
                    "train/loss":      loss_accum.item(),
                    "train/lr":        lr,
                    "train/grad_norm": grad_norm.item(),
                    "train/tok_per_s": tok_per_sec,
                    "tokens_trained":  tokens_trained,
                }, step=step)

        # --- Validation ---
        if step % args.val_every == 0 and step > 0:
            val_loss = estimate_val_loss(model, val_loader, args.val_batches, device)
            if world_size > 1:
                vl = torch.tensor(val_loss, device=device)
                dist.all_reduce(vl, op=dist.ReduceOp.AVG)
                val_loss = vl.item()
            if is_master:
                print(f"  [val] step {step}  val_loss {val_loss:.4f}", flush=True)
                if wandb_run:
                    wandb_run.log({"val/loss": val_loss, "tokens_trained": tokens_trained}, step=step)

        # --- Checkpoint ---
        if is_master and step % args.save_every == 0 and step > 0:
            ckpt_path = ckpt_dir / f"step_{step:08d}.pt"
            save_checkpoint(
                ckpt_path, model, optimizer,
                train_loader.state_dict(),
                step, tokens_trained, args, config,
            )
            # Keep only the last 3 checkpoints to save disk space
            all_ckpts = sorted(ckpt_dir.glob("step_*.pt"))
            for old in all_ckpts[:-3]:
                old.unlink()
            print(f"  [ckpt] saved {ckpt_path.name}", flush=True)

    # --- Done ---
    if is_master:
        print(f"\nTraining complete: {tokens_trained / 1e9:.2f}B tokens in {(time.time() - t_start) / 3600:.1f}h")

        # Final checkpoint
        final_path = ckpt_dir / "final.pt"
        raw = model.module if isinstance(model, DDP) else model
        torch.save({"step": total_steps, "tokens": tokens_trained, "model": raw.state_dict(), "config": vars(config)}, final_path)
        print(f"Final model saved: {final_path}")

        if wandb_run:
            wandb_run.finish()

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
