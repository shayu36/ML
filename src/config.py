"""全局常量与路径。

ROOT 自动定位为本包/仓库根目录（src/ 的上级），可移植到任意机器/路径。
可用环境变量覆盖：ML_BIG_ROOT（仓库根）、ML_BIG_DATA（数据目录）。
"""
import os

ROOT = os.environ.get("ML_BIG_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = os.environ.get("ML_BIG_DATA") or os.path.join(ROOT, "data")
TRAIN_IMG_DIR = os.path.join(BASE_DIR, "train", "images")
TEST_IMG_DIR = os.path.join(BASE_DIR, "test", "images")
TRAIN_LABELS_PATH = os.path.join(BASE_DIR, "train", "labels.csv")
SUBMISSION_SAMPLE_PATH = os.path.join(BASE_DIR, "submission_sample.csv")
RUNS_DIR = os.path.join(ROOT, "runs")

CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CHAR_TO_IDX = {c: i for i, c in enumerate(CHARSET)}
IDX_TO_CHAR = {i: c for i, c in enumerate(CHARSET)}
NUM_CLASSES = len(CHARSET)
NUM_CHARS = 5

# 训练/验证集划分固定 seed（与训练随机 seed 解耦，保证 leak-free 一致 val）
SPLIT_SEED = 42
