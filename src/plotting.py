"""标准训练曲线 + 验证集错例图。"""
import csv


def save_val_red_confusion(model, dataset, device, dtype, run_dir, batch=128):
    """保存红字位置的 36×36 真值→预测矩阵及排序后的非对角混淆对。"""
    import os
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader
    from .config import CHARSET, NUM_CLASSES

    loader = DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=8, pin_memory=True)
    counts = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long)
    model.eval()
    with torch.no_grad():
        for imgs, char_labels, is_red, _ in loader:
            imgs = imgs.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=dtype, enabled=device.type == "cuda"):
                char_logits, _ = model(imgs)
            pred = char_logits.argmax(-1).cpu()
            true = char_labels.cpu()
            mask = is_red.bool()
            flat = true[mask] * NUM_CLASSES + pred[mask]
            counts += torch.bincount(flat, minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES)

    matrix = pd.DataFrame(counts.numpy(), index=list(CHARSET), columns=list(CHARSET))
    matrix.index.name = "true"
    matrix.to_csv(os.path.join(run_dir, "val_red_confusion.csv"))

    records = []
    for true_idx, true_char in enumerate(CHARSET):
        true_total = int(counts[true_idx].sum())
        for pred_idx, pred_char in enumerate(CHARSET):
            count = int(counts[true_idx, pred_idx])
            if true_idx != pred_idx and count:
                records.append({
                    "true": true_char,
                    "pred": pred_char,
                    "count": count,
                    "true_total": true_total,
                    "error_rate": count / true_total,
                })
    columns = ["true", "pred", "count", "true_total", "error_rate"]
    pd.DataFrame(records, columns=columns).sort_values(
        ["count", "error_rate"], ascending=[False, False]
    ).to_csv(os.path.join(run_dir, "val_red_confusion_pairs.csv"), index=False)

    total = int(counts.sum())
    correct = int(counts.diag().sum())
    return correct / max(1, total), total


def save_val_errors(model, dataset, device, dtype, out_png, max_n=48, batch=128):
    """跑 val，收集红字串预测错的图，拼成 montage（标 真->预测）。返回错误数。"""
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from torchvision.io import read_image, ImageReadMode
    from .config import IDX_TO_CHAR

    loader = DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=8, pin_memory=True)
    model.eval()
    errs, idx = [], 0
    with torch.no_grad():
        for imgs, cl, isred, rstr in loader:
            imgs = imgs.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=dtype, enabled=device.type == "cuda"):
                clog, colog = model(imgs)
            cp, colp = clog.argmax(-1), (colog > 0).long()
            for i in range(imgs.shape[0]):
                pred = "".join(IDX_TO_CHAR[c.item()] for c, r in zip(cp[i], colp[i]) if r)
                if pred != rstr[i]:
                    errs.append((dataset.image_paths[idx], rstr[i], pred))
                idx += 1
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = min(max_n, len(errs))
    cols, rows_ = 6, max(1, (k + 5) // 6)
    fig, axes = plt.subplots(rows_, cols, figsize=(cols * 2.4, rows_ * 1.4))
    axes = np.array(axes).reshape(-1)
    for ax in axes:
        ax.axis("off")
    for j in range(k):
        p, t, pr = errs[j]
        axes[j].imshow(read_image(p, mode=ImageReadMode.RGB).permute(1, 2, 0).numpy())
        axes[j].set_title(f"T:{t} P:{pr}", fontsize=8)
    fig.suptitle(f"val errors: {len(errs)} wrong")
    fig.tight_layout()
    fig.savefig(out_png, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return len(errs)


def plot_curve(metrics_csv, out_png, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = list(csv.DictReader(open(metrics_csv)))
    if not rows:
        return
    ep = [int(r["epoch"]) for r in rows]

    def col(k):
        return [float(r[k]) for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # 左：损失 train vs val（过拟合视图）
    ax1.plot(ep, col("train_char"), color="tab:blue", label="train char loss")
    ax1.plot(ep, col("val_char"), color="tab:orange", label="val char loss")
    ax1.plot(ep, col("train_color"), "--", color="tab:blue", alpha=0.4, label="train color loss")
    ax1.plot(ep, col("val_color"), "--", color="tab:orange", alpha=0.4, label="val color loss")
    ax1.set_xlabel("epoch"); ax1.set_ylabel("loss"); ax1.set_yscale("log")
    ax1.grid(True, alpha=0.3); ax1.legend(fontsize=8)
    ax1.set_title("Loss: train vs val (gap = overfitting)")

    # 右：val 准确率
    rc = col("red_acc")
    ax2.plot(ep, col("char_acc"), color="tab:green", label="char_acc (per-pos)")
    ax2.plot(ep, col("color_acc"), color="tab:purple", label="color_acc (per-pos)")
    ax2.plot(ep, rc, color="tab:red", linewidth=2, label="red_acc (= metric)")
    best = max(rc); bep = ep[rc.index(best)]
    ax2.axhline(best, color="tab:red", ls=":", alpha=0.5)
    ax2.scatter([bep], [best], color="tab:red", zorder=5)
    ax2.annotate(f"best {best:.4f} @ep{bep}", (bep, best), fontsize=8,
                 xytext=(5, -12), textcoords="offset points")
    ax2.set_xlabel("epoch"); ax2.set_ylabel("val accuracy")
    ax2.grid(True, alpha=0.3); ax2.legend(fontsize=8, loc="lower right")
    ax2.set_title("Val accuracy (red_acc is the target metric)")

    fig.suptitle(f"{title}   best red_acc={best:.4f}")
    fig.tight_layout()
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)
