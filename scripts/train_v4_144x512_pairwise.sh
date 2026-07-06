#!/usr/bin/env bash
# Runs only after the clean 144x512 model reaches the configured validation gate.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train_self.py \
  --version v4_pairwise_144x512 \
  --model v4 --img_h 144 --img_w 512 --batch 40 \
  --epochs 50 --warmup 3 --aug lines --dropout 0.2 --weight_decay 0.05 \
  --red_char_weight 1.0 --label_smoothing 0.05 --focal_gamma 1.5 \
  --char_margin 0 --ohem_ratio 1.0 --pairwise_weight 0.1 --pairwise_margin 0.2 \
  --seed 42 --workers 12
