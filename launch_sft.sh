#!/bin/bash
# Launch Tyrian SFT on 2 GPUs.
#
# Usage:
#   ./launch_sft.sh            — start from final.pt
#   ./launch_sft.sh --resume   — resume from last SFT checkpoint

set -e
cd "$(dirname "$0")"

python3 -m torch.distributed.run \
  --nproc_per_node=2 \
  --master_port=29501 \
  sft_train.py \
  --batch_tokens  131072 \
  --micro_batch   4      \
  --seq_len       2048   \
  --epochs        3      \
  --max_lr        2e-5   \
  --min_lr        2e-6   \
  --warmup_steps  50     \
  --weight_decay  0.1    \
  --grad_clip     1.0    \
  --shard_dir     /media/training/tyrian/sft/shards      \
  --checkpoint_dir /media/training/tyrian/sft/checkpoints \
  --pretrain_ckpt /home/redptam/tyrian/checkpoints/final.pt \
  --expected_train_tokens 44822070 \
  --val_every  50  \
  --save_every 100 \
  --wandb_project tyrian-sft \
  "$@"
