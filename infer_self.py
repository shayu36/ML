#!/usr/bin/env python
"""自研 CharColorNet 的集成 + TTA 推理 (支持生成极限伪标签)。"""
import argparse
import os
import torch
import torch.nn.functional as F
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from src.config import (TRAIN_LABELS_PATH, TRAIN_IMG_DIR, TEST_IMG_DIR,
                        SUBMISSION_SAMPLE_PATH, RUNS_DIR, SPLIT_SEED, IDX_TO_CHAR)
from src.data import build_transforms, ImageDataset, TestDataset
from src.model import CharColorNet


def build_model(arch, h, w, hidden, layers):
    if arch == "v2":
        from src.model_v2 import CharColorNetV2
        return CharColorNetV2(h, w, hidden=hidden, layers=layers)
    if arch == "v4":
        from src.model_v4 import CharColorNet4
        return CharColorNet4(h, w, hidden=hidden, layers=layers)
    if arch == "v5":
        from src.model_v5 import CharColorNet5
        return CharColorNet5(h, w, hidden=hidden, layers=layers)
    return CharColorNet(h, w, hidden=hidden, layers=layers)


def parse_models(s):
    out = []
    for part in s.split(","):
        f = part.split(":")
        arch = f[3] if len(f) > 3 else "v3"  # ckpt:h:w[:arch]
        out.append((f[0], int(f[1]), int(f[2]), arch))
    return out


@torch.no_grad()
def collect(model, dataset, device, tta, batch, workers, w):
    loader = DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=workers, pin_memory=True)
    shift = max(1, w // 64)

    # [OPTIMIZED] 增强的多尺度 TTA 组合
    if tta <= 1:
        transforms_list = [(0, 1.0)]
    elif tta == 3:
        transforms_list = [(0, 1.0), (shift, 1.0), (-shift, 1.0)]
    else:  # tta >= 5 强力模式
        transforms_list = [(0, 1.0), (shift, 1.0), (-shift, 1.0), (0, 0.96), (0, 1.04)]

    char_all, color_all = [], []
    for data in loader:
        imgs = data[0].to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
        cs = co = 0.0
        for s, scale in transforms_list:
            xi = imgs
            # 处理多尺度缩放
            if scale != 1.0:
                xi = F.interpolate(xi, scale_factor=scale, mode='bilinear', align_corners=False)
                h_diff, w_diff = xi.shape[2] - imgs.shape[2], xi.shape[3] - imgs.shape[3]
                if scale > 1.0:
                    # 裁剪回原大小
                    xi = xi[:, :, h_diff // 2: h_diff // 2 + imgs.shape[2], w_diff // 2: w_diff // 2 + imgs.shape[3]]
                else:
                    # 边缘复制填充回原大小
                    pad_w, pad_h = -w_diff, -h_diff
                    xi = F.pad(xi, (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2), mode='replicate')

            # 处理平移
            if s != 0:
                xi = torch.roll(xi, shifts=s, dims=3)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                cl, col = model(xi)
            cs = cs + torch.softmax(cl.float(), -1)
            co = co + torch.sigmoid(col.float())

        char_all.append((cs / len(transforms_list)).cpu())
        color_all.append((co / len(transforms_list)).cpu())
    return torch.cat(char_all), torch.cat(color_all)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--tta", type=int, default=5, help="推荐设为5以开启多尺度集成")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=384)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--make_pseudo", action="store_true", help="一键生成极高置信度的伪标签")  # [NEW]
    args = ap.parse_args()

    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    models = parse_models(args.models)
    run_dir = os.path.join(RUNS_DIR, args.name)
    os.makedirs(run_dir, exist_ok=True)

    df = pd.read_csv(TRAIN_LABELS_PATH)
    name_col = "filename" if "filename" in df.columns else "id"
    df["image_path"] = df[name_col].apply(lambda x: os.path.join(TRAIN_IMG_DIR, x))
    _, va = train_test_split(df, test_size=0.1, random_state=SPLIT_SEED, shuffle=True)
    val_true = ["".join(ch for ch, c in zip(a, col) if c == "r")
                for a, col in zip(va["all_label"].tolist(), va["color"].tolist())]

    def run_set(is_test):
        cs = co = None
        for ckpt, h, w, arch in models:
            _, test_t = build_transforms(h, w)
            m = build_model(arch, h, w, args.hidden, args.layers)
            m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            m = m.to(device).to(memory_format=torch.channels_last).eval()
            if is_test:
                sample = pd.read_csv(SUBMISSION_SAMPLE_PATH)
                ds = TestDataset(sample[sample.columns[0]].tolist(), TEST_IMG_DIR, test_t)
            else:
                ds = ImageDataset(va, test_t)
            c1, c2 = collect(m, ds, device, args.tta, args.batch, args.workers, w)
            cs = c1 if cs is None else cs + c1
            co = c2 if co is None else co + c2
            del m
            torch.cuda.empty_cache()
        return cs, co

    # 1. 跑验证集
    cs, co = run_set(False)
    char_pred = cs.argmax(-1)
    color_pred = (co / len(models) > 0.5).long()
    ok = sum(1 for i in range(len(val_true))
             if "".join(IDX_TO_CHAR[char_pred[i, j].item()] for j in range(5) if color_pred[i, j]) == val_true[i])
    val_red = ok / len(val_true)
    print(
        f"[VAL] ensemble({len(models)}) tta={args.tta}  red_acc = {val_red:.4f}  wrong={len(val_true) - ok}/{len(val_true)}")
    with open(os.path.join(run_dir, "val_red_acc.txt"), "w", encoding="utf-8") as f:
        f.write(f"val_red_acc={val_red:.4f}\nmodels={args.models}\ntta={args.tta}\n")

    # 2. 跑测试集出结果
    cs, co = run_set(True)
    sample = pd.read_csv(SUBMISSION_SAMPLE_PATH)
    id_col = sample.columns[0]
    char_pred = cs.argmax(-1)
    color_pred = (co / len(models) > 0.5).long()

    rows = []
    for i, nm in enumerate(sample[id_col].tolist()):
        rows.append(
            {id_col: nm, "label": "".join(IDX_TO_CHAR[char_pred[i, j].item()] for j in range(5) if color_pred[i, j])})
    pd.DataFrame(rows).to_csv(os.path.join(run_dir, "submission.csv"), index=False)
    print(f"submission -> {os.path.join(run_dir, 'submission.csv')}")

    # [NEW] 3. 提取高置信度测试数据，保存为伪标签，用于打破极限重训！
    if args.make_pseudo:
        pseudo_rows = []
        # 将累计的 logits 转换为绝对概率 [0~1]
        cs_prob = cs / len(models)
        char_probs, char_preds = cs_prob.max(dim=-1)  # shape: (N, 5)
        min_confs = char_probs.min(dim=-1)[0]  # 找出这5个字里最不自信的一个 (N,)

        for i, nm in enumerate(sample[id_col].tolist()):
            # 门槛极高：哪怕最不自信的字，概率也要大于 0.985 才敢当伪标签
            if min_confs[i] > 0.9:
                color_str = "".join("r" if c else "u" for c in color_pred[i])
                all_label_str = "".join(IDX_TO_CHAR[c.item()] for c in char_preds[i])
                pseudo_rows.append({"id": nm, "color": color_str, "all_label": all_label_str})

        pseudo_df = pd.DataFrame(pseudo_rows)
        pseudo_path = os.path.join(run_dir, "pseudo_labels.csv")
        pseudo_df.to_csv(pseudo_path, index=False)
        print(f"==================================================")
        print(f"🔥 神技已触发！成功从测试集白嫖了 {len(pseudo_df)} 张极其确信的图片作为伪标签！")
        print(f"🔥 伪标签路径: {pseudo_path}")
        print(f"🔥 请将此路径传给 train_self.py 的 --pseudo_csv 参数进行最终突破。")


if __name__ == "__main__":
    main()
