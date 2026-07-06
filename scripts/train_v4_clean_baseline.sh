#!/usr/bin/env bash
# 可信基线：保留验证码干扰线，不使用伪标签、OHEM、全局 margin 或专项损失。
set -euo pipefail
cd "$(dirname "$0")/.."

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train_self.py \
  --version v4_clean_128x448 \
  --model v4 --img_h 128 --img_w 448 --batch 64 \
  --epochs 50 --warmup 3 --aug lines --dropout 0.2 --weight_decay 0.05 \
  --red_char_weight 1.0 --label_smoothing 0.05 --focal_gamma 1.5 \
  --char_margin 0 --ohem_ratio 1.0 --pairwise_weight 0.0 --pairwise_margin 0.2 \
  --seed 42 --workers 12
