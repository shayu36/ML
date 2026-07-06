#!/bin/bash
# s3 — v2 架构（颜色前端: 脑补补全 + 绝对红/边界差异化门控）。best val Red Acc = 0.9922
# 先: conda activate mlbig
set -e
cd "$(dirname "$0")/.."
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train_self.py \
  --version s3_v2 --model v2 --img_h 128 --img_w 448 --batch 160 \
  --epochs 50 --aug lines --dropout 0.2 --weight_decay 0.05 \
  --red_char_weight 1.0 --label_smoothing 0.05 --focal_gamma 0 --seed 42 --workers 20
