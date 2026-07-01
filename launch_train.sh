#!/bin/bash
# Launch Tyrian pre-training on 2 GPUs.
# Close LM Studio first to free up VRAM.
#
# Usage:
#   ./launch_train.sh            — start fresh
#   ./launch_train.sh --resume   — resume from last checkpoint

set -e
cd "$(dirname "$0")"

python3 -m torch.distributed.run \
  --nproc_per_node=2 \
  --master_port=29500 \
  train.py \
  --batch_tokens 524288 \
  --micro_batch  16      \
  --compile              \
  --seq_len      2048    \
  --max_lr       3e-4    \
  --min_lr       3e-5    \
  --warmup_steps 2000    \
  --weight_decay 0.1     \
  --grad_clip    1.0     \
  --total_tokens 18000000000 \
  --shard_dir    /media/training/tyrian/data/shards      \
  --checkpoint_dir /media/training/tyrian/checkpoints   \
  --wandb_project tyrian \
  --val_every  250  \
  --save_every 1000 \
  "$@"
