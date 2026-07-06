#!/usr/bin/env bash
# 单变量分辨率实验：保持 clean baseline 的损失和增强，仅提升 v4 局部特征分辨率。
set -euo pipefail
cd "$(dirname "$0")/.."

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train_self.py \
  --version v4_clean_144x512 \
  --model v4 --img_h 144 --img_w 512 --batch 40 \
  --epochs 50 --warmup 3 --aug lines --dropout 0.2 --weight_decay 0.05 \
  --red_char_weight 1.0 --label_smoothing 0.05 --focal_gamma 1.5 \
  --char_margin 0 --ohem_ratio 1.0 --pairwise_weight 0.0 --pairwise_margin 0.2 \
  --seed 42 --workers 12
