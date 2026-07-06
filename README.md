# ML_BIG 红色字符识别 —— 最佳三模型 + 集成（精简交付包）

验证码识别红色字符（5字符/图，0-9A-Z，每字符红/非红），输出红字串。指标 = **Red Acc**（整图完全匹配）。
**完全自研，无预训练 / 无 torchvision 现成模型。** 干净 leak-free val（split seed=42）成绩：

| 方式 | 架构 | 启动脚本 | 权重 | 预测结果 | Red Acc |
|---|---|---|---|---|---|
| s3 | v2 颜色前端(脑补+差异化门控) `src/model_v2.py` | `scripts/train_s3_v2.sh` | `runs/s3_v2/best_model.pt` | `results/s3_submission.csv` | 0.9922 |
| s4 | v3 多尺度(局部/8+全局/16+遮挡门控) `src/model.py` | `scripts/train_s4_v3.sh` | `runs/s4_v3/best_model.pt` | `results/s4_submission.csv` | 0.9916 |
| s6 | v4 检测-裁剪-识别(coord+裁块+局部CNN) `src/model_v4.py` | `scripts/train_s6_v4.sh` | `runs/s6_v4/best_model.pt` | `results/s6_submission.csv` | 0.9922 |
| **集成+TTA** | 上三者概率平均+TTA `infer_self.py` | `scripts/ensemble_tta.sh` | (用上面三个) | `results/ensemble_tta_submission.csv` | **0.9930** |

## 目录结构
```
src/        自研代码: config/blocks/color/data/engine/plotting + model.py(v3)/model_v2.py/model_v4.py
train_self.py   训练入口   infer_self.py  集成+TTA入口
scripts/    4 个启动脚本（上表）
runs/       三模型训练好的 best_model.pt（可直接集成，无需重训）
results/    三个单模型 + 集成 的 submission.csv（test 预测）
```

## 环境
```bash
conda create -n mlbig python=3.11 -y && conda activate mlbig
pip install torch torchvision numpy pandas scikit-learn pillow matplotlib
# 数据放到 src/config.py 的 BASE_DIR：data/{train/images, train/labels.csv, test/images, submission_sample.csv}
```

## 用法
```bash
conda activate mlbig
# A) 直接复现最佳集成 0.9930（用附带权重，无需重训）：
bash scripts/ensemble_tta.sh        # -> runs/ensemble_tta/submission.csv

# B) 从零复现三个单模型，再集成：
bash scripts/train_s3_v2.sh
bash scripts/train_s4_v3.sh
bash scripts/train_s6_v4.sh
bash scripts/ensemble_tta.sh
```

## 共享训练配方
固定 split seed=42（与随机 seed 解耦，集成无泄漏）、bf16+channels_last、AdamW+warmup3+cosine、
EMA(含 BN buffer)、grad clip 1.0、随机干扰线增广、label smoothing 0.05、红字位置加权 1.0、dropout 0.2、wd 0.05、50 epoch。

## 注意（继续开发参考）
- 瓶颈是 char 在重度遮挡下识别（color 已 0.9998 解决）；所有稳定架构单模型 plateau ~0.992，集成 0.9930，接近该噪声验证码数据天花板。
- **torch.compile 在本代码+bf16 会 NaN，禁用**；大模型/高分辨率必须 warmup+grad clip；EMA 必须含 BN buffer。
