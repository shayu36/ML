#!/usr/bin/env python
"""Phase 2 自研模型训练入口（无预训练 / 无 torchvision 现成模型）。

产物与 Phase1 一致：runs/<version>/{config.json, metrics.csv, curve.png,
best_model.pt(gitignore), submission.csv, train.log}。

示例:
  python train_self.py --version s1_charcolor --img_h 96 --img_w 384 --batch 256 --epochs 50
"""
import argparse
import csv
import json
import os
import random
import subprocess
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from src.config import (TRAIN_LABELS_PATH, TRAIN_IMG_DIR, TEST_IMG_DIR,
                        SUBMISSION_SAMPLE_PATH, RUNS_DIR, SPLIT_SEED, IDX_TO_CHAR)
from src.data import build_transforms, ImageDataset, TestDataset
from src.model import CharColorNet
from src.engine import EMA, train_epoch, evaluate


def build_net(args):
    """模型工厂（懒加载，只依赖被选中的模型文件）。"""
    kw = dict(hidden=args.hidden, layers=args.layers, dropout=args.dropout)
    h, w = args.img_h, args.img_w
    if args.model == "v2":
        from src.model_v2 import CharColorNetV2; return CharColorNetV2(h, w, **kw)
    if args.model == "v4":
        from src.model_v4 import CharColorNet4; return CharColorNet4(h, w, **kw)
    if args.model == "v5":
        from src.model_v5 import CharColorNet5; return CharColorNet5(h, w, **kw)
    if args.model == "v6":
        from src.model_v6 import CharColorNet6; return CharColorNet6(h, w, **kw)
    if args.model == "v7":
        from src.model_v7 import CharColorNet7; return CharColorNet7(h, w, **kw)
    return CharColorNet(h, w, **kw)  # v3 默认


def log_factory(path):
    f = open(path, "a", buffering=1)

    def log(*a):
        msg = " ".join(str(x) for x in a)
        print(msg, flush=True)
        f.write(msg + "\n")
    return log


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", os.path.dirname(RUNS_DIR),
                                        "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "nogit"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--img_h", type=int, default=96)
    ap.add_argument("--img_w", type=int, default=384)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--weight_decay", type=float, default=0.02)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--label_smoothing", type=float, default=0.05)
    ap.add_argument("--color_weight", type=float, default=1.0)
    ap.add_argument("--red_char_weight", type=float, default=0.0,
                    help="红色位置 char 损失额外权重(1+red_w)，聚焦真正影响 red_acc 的字符")
    ap.add_argument("--focal_gamma", type=float, default=2.0,
                    help="Focal Loss gamma：自动聚焦低置信度(易混)字符，数据驱动无需手写字符对")
    ap.add_argument("--ema_decay", type=float, default=0.999)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--hidden", type=int, default=384)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--model", default="v3", choices=["v2", "v3", "v4", "v5", "v6", "v7"],
                    help="v2=颜色前端脑补; v3=多尺度; v4=检测裁剪; v5=局部主导; v6=注意力局部头(不稳); v7=红色隔离")
    ap.add_argument("--char_margin", type=float, default=0.0,
                    help="large-margin softmax：真值类 logit 减 margin，拉开混淆类距离")
    ap.add_argument("--ohem_ratio", type=float, default=1.0, help="参与 char loss 的样本比例；基线使用全部样本")
    ap.add_argument("--pairwise_weight", type=float, default=0.0,
                    help="红字 1/7、S/5、I/1 专项间隔损失权重；基线为 0")
    ap.add_argument("--pairwise_margin", type=float, default=0.2,
                    help="红字专项易混对要求的最小 logit 间隔")
    ap.add_argument("--compile", action="store_true", help="torch.compile 加速(不影响精度)")
    ap.add_argument("--aug", default="lines", choices=["lines", "light", "none"])
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--pseudo_csv", type=str, default="", help="高质量预测的伪标签CSV，用于突破极限")
    args = ap.parse_args()

    run_dir = os.path.join(RUNS_DIR, args.version)
    os.makedirs(run_dir, exist_ok=True)
    log = log_factory(os.path.join(run_dir, "train.log"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    cfg = vars(args).copy()
    cfg.update(git_commit=git_commit(), device=str(device), arch="CharColorNet(self-built)")
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    log("config:", json.dumps(cfg))

    train_t, test_t = build_transforms(args.img_h, args.img_w, args.aug)
    df = pd.read_csv(TRAIN_LABELS_PATH)
    name_col = "filename" if "filename" in df.columns else "id"
    df["image_path"] = df[name_col].apply(lambda x: os.path.join(TRAIN_IMG_DIR, x))
    if args.pseudo_csv and os.path.exists(args.pseudo_csv):
        pdf = pd.read_csv(args.pseudo_csv)
        pdf["image_path"] = pdf[pdf.columns[0]].apply(lambda x: os.path.join(TEST_IMG_DIR, x))
        # 伪标签全放入训练集，不参与验证
        tr, va = train_test_split(df, test_size=args.val_frac, random_state=SPLIT_SEED, shuffle=True)
        tr = pd.concat([tr, pdf], ignore_index=True)
        log(f"Loaded {len(pdf)} pseudo-labels! Total train size: {len(tr)}")
    else:
        tr, va = train_test_split(df, test_size=args.val_frac, random_state=SPLIT_SEED, shuffle=True)
    lk = dict(num_workers=args.workers, pin_memory=True)
    if args.workers > 0:
        lk.update(persistent_workers=True, prefetch_factor=4)
    train_loader = DataLoader(ImageDataset(tr, train_t), batch_size=args.batch, shuffle=True, drop_last=True, **lk)
    val_loader = DataLoader(ImageDataset(va, test_t), batch_size=args.batch, shuffle=False, **lk)

    model = build_net(args)
    model = model.to(device).to(memory_format=torch.channels_last)
    if args.compile:
        model = torch.compile(model)
    nparam = sum(p.numel() for p in model.parameters()) / 1e6
    log(f"CharColorNet params={nparam:.2f}M  feat_dim={model.feat_dim}  n_tokens={model.n_tokens}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warm = torch.optim.lr_scheduler.LinearLR(optimizer, 0.01, 1.0, total_iters=args.warmup)
    cos = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs - args.warmup), eta_min=1e-6)
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [warm, cos], milestones=[args.warmup])
    ema = EMA(model, decay=args.ema_decay)

    ckpt = os.path.join(run_dir, "best_model.pt")
    mf = open(os.path.join(run_dir, "metrics.csv"), "w", newline="")
    wr = csv.writer(mf)
    wr.writerow(["epoch", "lr", "train_loss", "train_char", "train_color", "train_pair",
                 "val_loss", "val_char", "val_color", "val_pair", "char_acc", "color_acc",
                 "red_acc", "epoch_time", "best_red_acc"])
    mf.flush()

    history = {"epoch": [], "red_acc": [], "lr": []}
    best, patience = 0.0, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        lr_used = optimizer.param_groups[0]["lr"]
        trl, trc, trco, trpair = train_epoch(model, train_loader, optimizer, device, dtype, ema,
                                             args.label_smoothing, args.color_weight, args.clip,
                                             args.red_char_weight, args.focal_gamma, args.char_margin,
                                             args.ohem_ratio, args.pairwise_weight, args.pairwise_margin)
        scheduler.step()
        ema.store_and_apply(model)
        val = evaluate(model, val_loader, device, dtype, args.label_smoothing, args.color_weight,
                       args.red_char_weight, args.focal_gamma, args.char_margin,
                       args.pairwise_weight, args.pairwise_margin)
        dt = time.time() - t0
        history["epoch"].append(epoch); history["red_acc"].append(val["red_acc"]); history["lr"].append(lr_used)
        improved = val["red_acc"] > best
        if improved:
            best = val["red_acc"]
            state = model._orig_mod.state_dict() if hasattr(model, "_orig_mod") else model.state_dict()
            torch.save(state, ckpt)
            patience = 0
        else:
            patience += 1
        ema.restore(model)
        wr.writerow([epoch, f"{lr_used:.6e}", f"{trl:.4f}", f"{trc:.4f}", f"{trco:.4f}", f"{trpair:.4f}",
                     f"{val['loss']:.4f}", f"{val['char_loss']:.4f}", f"{val['color_loss']:.4f}", f"{val['pair_loss']:.4f}",
                     f"{val['char_acc']:.4f}", f"{val['color_acc']:.4f}", f"{val['red_acc']:.4f}",
                     f"{dt:.1f}", f"{best:.4f}"]); mf.flush()
        log(f"E{epoch:02d} lr={lr_used:.2e} t={dt:.0f}s | train {trl:.3f}(c{trc:.3f}, p{trpair:.3f}) | "
            f"val char={val['char_acc']:.4f} color={val['color_acc']:.4f} pair={val['pair_loss']:.4f} red={val['red_acc']:.4f} "
            f"| best={best:.4f}{'  <==' if improved else ''}")
        if patience >= args.patience:
            log(f"early stop @ {epoch}")
            break
    mf.close()
    log(f"BEST Red Acc = {best:.4f}")

    try:
        from src.plotting import plot_curve
        plot_curve(os.path.join(run_dir, "metrics.csv"), os.path.join(run_dir, "curve.png"), args.version)
    except Exception as e:
        log("plot failed:", e)

    # test -> submission
    log("predict test ...")
    infer = build_net(args)
    infer.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    infer = infer.to(device).to(memory_format=torch.channels_last).eval()
    sample = pd.read_csv(SUBMISSION_SAMPLE_PATH)
    id_col = sample.columns[0]
    test_loader = DataLoader(TestDataset(sample[id_col].tolist(), TEST_IMG_DIR, test_t),
                             batch_size=args.batch * 2, shuffle=False, num_workers=args.workers, pin_memory=True)
    rows = []
    with torch.no_grad():
        for imgs, names in test_loader:
            imgs = imgs.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=dtype, enabled=device.type == "cuda"):
                clog, colog = infer(imgs)
            cpred = clog.argmax(-1); colorpred = (colog > 0).long()
            for nm, cp, rp in zip(names, cpred, colorpred):
                rows.append({id_col: nm, "label": "".join(IDX_TO_CHAR[c.item()] for c, r in zip(cp, rp) if r.item())})
    pd.DataFrame(rows).to_csv(os.path.join(run_dir, "submission.csv"), index=False)
    log(f"submission rows={len(rows)}")

    # 验证集错例图（每次训练自动产出，便于判断瓶颈）
    try:
        from src.plotting import save_val_errors
        ne = save_val_errors(infer, ImageDataset(va, test_t), device, dtype,
                             os.path.join(run_dir, "val_errors.png"))
        log(f"val_errors.png saved: {ne} wrong")
    except Exception as e:
        log("val_errors failed:", e)
    try:
        from src.plotting import save_val_red_confusion
        red_char_acc, red_char_total = save_val_red_confusion(
            infer, ImageDataset(va, test_t), device, dtype, run_dir
        )
        log(f"val_red_confusion saved: red-char accuracy={red_char_acc:.4f} total={red_char_total}")
    except Exception as e:
        log("val_red_confusion failed:", e)
    log("DONE")


if __name__ == "__main__":
    main()
