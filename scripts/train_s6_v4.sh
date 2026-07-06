#!/bin/bash
# s6 — v4 架构（检测-裁剪-识别: coord 头预测位置 -> grid_sample 裁高清块 -> 局部 CNN）。best val Red Acc = 0.9922
# 先: conda activate mlbig
set -e
cd "$(dirname "$0")/.."
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train_self.py \
  --version s6_v4 --model v4 --img_h 128 --img_w 448 --batch 96 \
  --epochs 50 --aug lines --dropout 0.2 --weight_decay 0.05 \
  --red_char_weight 1.0 --label_smoothing 0.05 --focal_gamma 1.5 --seed 42 --workers 20
