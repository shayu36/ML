#!/bin/bash
# 集成 + TTA：s3(v2) + s4(v3) + s6(v4) 概率平均 + 宽度平移 TTA。best val Red Acc = 0.9930（当前最佳）
# 先: conda activate mlbig；需 runs/{s3_v2,s4_v3,s6_v4}/best_model.pt（本包已附带，或先跑三个 train 脚本）
set -e
cd "$(dirname "$0")/.."
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python infer_self.py \
  --name ensemble_tta --tta 3 \
  --models runs/s3_v2/best_model.pt:128:448:v2,runs/s4_v3/best_model.pt:128:448:v3,runs/s6_v4/best_model.pt:128:448:v4
