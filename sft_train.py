"""
TyrianLM supervised fine-tuning.

Loads from the pretrained final.pt and trains on SFT shards where
labels are -100 for system/user tokens and real token ids for assistant tokens.

Launch:
    torchrun --nproc_per_node=2 sft_train.py
    torchrun --nproc_per_node=2 sft_train.py --resume
"""

import os, sys, math, time, json, argparse, contextlib
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from model import ModelConfig, TyrianLM
from sft_loader import SFTDataLoader
from lr_schedule import get_lr


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()

    # Data
    p.add_argument("--shard_dir",      default="/media/training/tyrian/sft/shards")
    p.add_argument("--pretrain_ckpt",  default="/home/redptam/tyrian/checkpoints/final.pt")
    p.add_argument("--checkpoint_dir", default="/media/training/tyrian/sft/checkpoints")

    # Batch
    p.add_argument("--batch_tokens",   type=int, default=131_072,  # 128K
                   help="Effective tokens per optimizer step")
    p.add_argument("--micro_batch",    type=int, default=4)
    p.add_argument("--seq_len",        type=int, default=2048)

    # Training duration
    p.add_argument("--epochs",         type=int, default=3)
    p.add_argument("--expected_train_tokens", type=int, default=38_000_000,
                   help="Expected total train tokens after data pipeline finishes (used to estimate total_steps)")

    # Optimiser
    p.add_argument("--max_lr",         type=float, default=2e-5)
    p.add_argument("--min_lr",         type=float, default=2e-6)
    p.add_argument("--warmup_steps",   type=int,   default=50)
    p.add_argument("--weight_decay",   type=float, default=0.1)
    p.add_argument("--grad_clip",      type=float, default=1.0)
    p.add_argument("--beta1",          type=float, default=0.9)
    p.add_argument("--beta2",          type=float, default=0.95)

    # Logging / checkpointing
    p.add_argument("--save_every",     type=int, default=100)
    p.add_argument("--val_every",      type=int, default=50)
    p.add_argument("--val_batches",    type=int, default=50)
    p.add_argument("--log_every",      type=int, default=10)

    # Misc
    p.add_argument("--resume",         action="store_true")
    p.add_argument("--compile",        action="store_true")
    p.add_argument("--wandb_project",  default="tyrian-sft")
    p.add_argument("--no_wandb",       action="store_true")
    p.add_argument("--seed",           type=int, default=42)

    return p.parse_args()


# ---------------------------------------------------------------------------
# Optimizer (same weight decay logic as pretraining)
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
        groups, lr=args.max_lr,
        betas=(args.beta1, args.beta2),
        eps=1e-8, fused=True,
    )


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def save_checkpoint(path, model, optimizer, loader_state, step, epoch, args, config):
    raw = model.module if isinstance(model, DDP) else model
    if hasattr(raw, "_orig_mod"):
        raw = raw._orig_mod
    ckpt = {
        "step":      step,
        "epoch":     epoch,
        "model":     raw.state_dict(),
        "optimizer": optimizer.state_dict(),
        "loader":    loader_state,
        "args":      vars(args),
        "config":    vars(config),
    }
    tmp = path.with_suffix(".tmp")
    torch.save(ckpt, tmp)
    tmp.rename(path)


def load_pretrain_weights(path, model):
    """Load only model weights from the pretrained checkpoint."""
    ckpt  = torch.load(path, map_location="cpu", weights_only=False)
    raw   = model.module if isinstance(model, DDP) else model
    if hasattr(raw, "_orig_mod"):
        raw = raw._orig_mod
    state = ckpt["model"]
    if any(k.startswith("_orig_mod.") for k in state):
        state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    raw.load_state_dict(state)
    return ckpt.get("step", 0), ckpt.get("tokens", 0)


def load_sft_checkpoint(path, model, optimizer):
    ckpt  = torch.load(path, map_location="cpu", weights_only=False)
    raw   = model.module if isinstance(model, DDP) else model
    if hasattr(raw, "_orig_mod"):
        raw = raw._orig_mod
    state = ckpt["model"]
    if any(k.startswith("_orig_mod.") for k in state):
        state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    raw.load_state_dict(state)
    optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt["step"], ckpt["epoch"], ckpt.get("loader", {})


def latest_checkpoint(ckpt_dir: Path):
    ckpts = sorted(ckpt_dir.glob("sft_step_*.pt"))
    return ckpts[-1] if ckpts else None


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

@torch.no_grad()
def estimate_val_loss(model, val_loader, val_batches, device):
    model.eval()
    losses, n = [], 0
    for x, y in val_loader:
        if n >= val_batches:
            break
        x, y = x.to(device), y.to(device)
        # Only count batches that have something to predict
        if (y != -100).sum() == 0:
            continue
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        if loss is not None and not loss.isnan():
            losses.append(loss.item())
        n += 1
    model.train()
    return sum(losses) / len(losses) if losses else float("nan")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    dist.init_process_group(backend="nccl")
    rank       = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    device     = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    is_master  = (rank == 0)

    torch.manual_seed(args.seed + rank)

    tokens_per_step = args.micro_batch * args.seq_len * world_size
    grad_accum      = max(1, args.batch_tokens // tokens_per_step)

    # --- Model (start from pretrained weights) ---
    config = ModelConfig()
    model  = TyrianLM(config).to(device, dtype=torch.bfloat16)

    if args.compile:
        model = torch.compile(model)

    model = DDP(model, device_ids=[local_rank])
    optimizer = configure_optimizer(model, args)

    # --- Data loaders ---
    train_loader = SFTDataLoader(
        shard_dir  = args.shard_dir,
        split      = "train",
        seq_len    = args.seq_len,
        batch_size = args.micro_batch,
        rank       = rank,
        world_size = world_size,
        seed       = args.seed,
    )
    val_loader = SFTDataLoader(
        shard_dir  = args.shard_dir,
        split      = "val",
        seq_len    = args.seq_len,
        batch_size = args.micro_batch,
        rank       = rank,
        world_size = world_size,
        seed       = args.seed,
    )

    # Use the expected final token count so total_steps is stable even
    # when training starts before the data pipeline finishes.
    steps_per_epoch = max(1, args.expected_train_tokens // args.batch_tokens)
    total_steps     = steps_per_epoch * args.epochs

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    start_step = 0
    start_epoch = 0

    if args.resume:
        ckpt_path = latest_checkpoint(ckpt_dir)
        if ckpt_path:
            if is_master:
                print(f"Resuming SFT from {ckpt_path}")
            start_step, start_epoch, loader_state = load_sft_checkpoint(ckpt_path, model, optimizer)
            train_loader.load_state_dict(loader_state)
            start_step += 1
        else:
            if is_master:
                print("No SFT checkpoint — loading pretrained weights.")
            load_pretrain_weights(args.pretrain_ckpt, model)
    else:
        if is_master:
            print(f"Loading pretrained weights from {args.pretrain_ckpt}")
        load_pretrain_weights(args.pretrain_ckpt, model)

    if is_master:
        print(f"\n{'='*60}")
        print(f"  Tyrian SFT")
        print(f"  world_size={world_size}  micro_batch={args.micro_batch}  seq_len={args.seq_len}")
        print(f"  grad_accum={grad_accum}  effective_batch={args.batch_tokens//1024}K tokens")
        print(f"  epochs={args.epochs}  ~{steps_per_epoch} steps/epoch  total~{total_steps}")
        print(f"  lr: {args.max_lr} → {args.min_lr}  warmup={args.warmup_steps}")
        print(f"{'='*60}\n")

    # --- WandB ---
    wandb_run = None
    if is_master and not args.no_wandb:
        try:
            import wandb
            wandb_run = wandb.init(
                project = args.wandb_project,
                name    = "tyrian-75M-sft",
                config  = {**vars(args), **vars(config)},
                resume  = "allow",
            )
        except Exception as e:
            print(f"WandB init failed: {e}")

    # --- Training loop ---
    model.train()
    optimizer.zero_grad()

    train_iter = iter(train_loader)
    t_step     = time.time()
    t_start    = time.time()
    step       = start_step

    while step < total_steps:

        lr = get_lr(step, args.warmup_steps, total_steps, args.max_lr, args.min_lr)
        for g in optimizer.param_groups:
            g["lr"] = lr

        loss_accum      = torch.tensor(0.0, device=device)
        has_valid_loss  = False

        for micro_step in range(grad_accum):
            x, y = next(train_iter)
            x, y = x.to(device), y.to(device)

            # Skip micro-batch if no tokens to predict (all labels = -100)
            if (y != -100).sum() == 0:
                continue

            sync_ctx = contextlib.nullcontext() if micro_step == grad_accum - 1 \
                       else model.no_sync()

            with sync_ctx:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y)
                if loss is not None and not loss.isnan():
                    (loss / grad_accum).backward()
                    loss_accum    += loss.detach() / grad_accum
                    has_valid_loss = True

        if not has_valid_loss:
            step += 1
            continue

        dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG)

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        optimizer.zero_grad()

        step_time = time.time() - t_step
        t_step    = time.time()

        if is_master and step % args.log_every == 0:
            tok_per_sec = args.batch_tokens / step_time
            elapsed_h   = (time.time() - t_start) / 3600
            eta_h       = (total_steps - step) * step_time / 3600
            epoch_frac  = step / max(1, steps_per_epoch)
            print(
                f"step {step:5d}/{total_steps}  epoch {epoch_frac:.2f}  "
                f"loss {loss_accum.item():.4f}  lr {lr:.2e}  "
                f"norm {grad_norm:.2f}  "
                f"{tok_per_sec/1e3:.0f}K tok/s  ETA {eta_h:.1f}h",
                flush=True,
            )
            if wandb_run:
                wandb_run.log({
                    "sft/loss":      loss_accum.item(),
                    "sft/lr":        lr,
                    "sft/grad_norm": grad_norm.item(),
                    "sft/epoch":     epoch_frac,
                }, step=step)

        if step % args.val_every == 0 and step > 0:
            val_loss = estimate_val_loss(model, val_loader, args.val_batches, device)
            if world_size > 1:
                vl = torch.tensor(val_loss, device=device)
                dist.all_reduce(vl, op=dist.ReduceOp.AVG)
                val_loss = vl.item()
            if is_master:
                print(f"  [val] step {step}  val_loss {val_loss:.4f}  ppl {math.exp(val_loss):.2f}", flush=True)
                if wandb_run:
                    wandb_run.log({"sft/val_loss": val_loss, "sft/val_ppl": math.exp(val_loss)}, step=step)

        if is_master and step % args.save_every == 0 and step > 0:
            ckpt_path = ckpt_dir / f"sft_step_{step:06d}.pt"
            save_checkpoint(ckpt_path, model, optimizer,
                            train_loader.state_dict(), step, train_loader.num_epochs_done(), args, config)
            # Keep last 3
            all_ckpts = sorted(ckpt_dir.glob("sft_step_*.pt"))
            for old in all_ckpts[:-3]:
                old.unlink()
            print(f"  [ckpt] saved {ckpt_path.name}", flush=True)

        step += 1

    # --- Final save ---
    if is_master:
        print(f"\nSFT complete in {(time.time()-t_start)/3600:.1f}h")
        final_path = ckpt_dir / "sft_final.pt"
        raw = model.module if isinstance(model, DDP) else model
        if hasattr(raw, "_orig_mod"):
            raw = raw._orig_mod
        torch.save({"step": step, "model": raw.state_dict(), "config": vars(config)}, final_path)
        print(f"Saved: {final_path}")
        if wandb_run:
            wandb_run.finish()

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
