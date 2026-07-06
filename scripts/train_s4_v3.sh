#!/bin/bash
# s4 — v3 架构（多尺度 局部/8 + 全局/16 + 遮挡门控）。best val Red Acc = 0.9916
# 先: conda activate mlbig
set -e
cd "$(dirname "$0")/.."
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train_self.py \
  --version s4_v3 --model v3 --img_h 128 --img_w 448 --batch 128 \
  --epochs 50 --aug lines --dropout 0.2 --weight_decay 0.05 \
  --red_char_weight 1.0 --label_smoothing 0.05 --focal_gamma 1.5 --seed 42 --workers 20
