"""训练 / 评估 / EMA / 损失 / 指标。"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import NUM_CLASSES, IDX_TO_CHAR, CHAR_TO_IDX


# 这些候选会在每轮训练后由红字混淆矩阵复核；基线中专项损失保持关闭。
PAIRWISE_CONFUSIONS = (("I", "1"), ("I", "L"), ("1", "7"))
PAIRWISE_CONFUSION_IDS = tuple(
    (CHAR_TO_IDX[left], CHAR_TO_IDX[right])
    for left, right in PAIRWISE_CONFUSIONS
)


class EMA:
    """带预热的 EMA，覆盖整个 state_dict（参数 + BN running_mean/var 等 buffer）。

    必须平均 buffer：否则评估时用"滞后的 EMA 参数 + 当前 BN 统计量"会错配，
    训练早期 BN 统计量剧变时导致 val 崩坏（train 不受影响，用 batch 统计量）。
    decay_t = min(decay, (1+t)/(10+t))。
    """

    def __init__(self, model, decay=0.999, warmup=True):
        self.decay, self.warmup, self.n = decay, warmup, 0
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self._backup = None

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1.0 + self.n) / (10.0 + self.n)) if self.warmup else self.decay
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if v.dtype.is_floating_point:
                s.mul_(d).add_(v.detach(), alpha=1.0 - d)
            else:
                s.copy_(v)  # num_batches_tracked 等整型 buffer 直接拷贝

    @torch.no_grad()
    def store_and_apply(self, model):
        self._backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow)

    @torch.no_grad()
    def restore(self, model):
        model.load_state_dict(self._backup)
        self._backup = None


def pairwise_margin_loss(logits, target, is_red, margin):
    """只在红字位置拉开 1/7、S/5、I/1 的真值与易混类。"""
    if margin <= 0:
        return logits.new_zeros(())

    true_logits = logits.gather(1, target.unsqueeze(1)).squeeze(1)
    red_mask = is_red.reshape(-1).to(logits.dtype)
    total = logits.new_zeros(())
    active_count = logits.new_zeros(())
    for left, right in PAIRWISE_CONFUSION_IDS:
        is_left = target.eq(left)
        is_right = target.eq(right)
        active = (is_left | is_right).to(logits.dtype) * red_mask
        rival = torch.where(is_left, torch.full_like(target, right), torch.full_like(target, left))
        rival_logits = logits.gather(1, rival.unsqueeze(1)).squeeze(1)
        total = total + (F.relu(margin - (true_logits - rival_logits)) * active).sum()
        active_count = active_count + active.sum()
    return total / active_count.clamp_min(1.0)


def compute_losses(char_logits, color_logits, char_labels, is_red, ls, cw, red_w=0.0,
                   focal_gamma=0.0, margin=0.0, ohem_ratio=1.0,
                   pairwise_weight=0.0, pairwise_margin=0.2):
    logits = char_logits.reshape(-1, NUM_CLASSES)
    tgt = char_labels.reshape(-1)

    # [OPTIMIZED] large-margin: 真值类 logit 减 margin（强行拉开形近字距离）
    if margin > 0:
        logits = logits - margin * F.one_hot(tgt, NUM_CLASSES).to(logits.dtype)

    ce = F.cross_entropy(logits, tgt, label_smoothing=ls, reduction="none")

    # [OPTIMIZED] Focal Loss: 自动聚焦低置信度样本
    if focal_gamma > 0:
        with torch.no_grad():
            p = F.softmax(logits, -1).gather(1, tgt.unsqueeze(1)).squeeze(1).clamp(1e-6, 1.0)
        ce = ((1.0 - p) ** focal_gamma) * ce

    # OHEM 样本挖掘
    if ohem_ratio < 1.0:
        k = max(1, int(ce.numel() * ohem_ratio))
        # 找到阈值，只保留 loss 大于阈值的难样本
        threshold = torch.kthvalue(ce, ce.numel() - k + 1)[0]
        ohem_mask = (ce >= threshold).to(ce.dtype)  # 修改为 .to(ce.dtype) 防止混合精度报错
    else:
        ohem_mask = 1.0

    # 红色位置加权 + OHEM 掩码
    w = (1.0 + red_w * is_red.reshape(-1)) * ohem_mask
    char_loss = (ce * w).sum() / (w.sum() + 1e-6)

    color_loss = F.binary_cross_entropy_with_logits(color_logits, is_red)
    pair_loss = pairwise_margin_loss(logits, tgt, is_red, pairwise_margin)
    total_loss = char_loss + cw * color_loss + pairwise_weight * pair_loss
    return total_loss, char_loss, color_loss, pair_loss


def _move(batch, device):
    imgs, cl, isred = batch[0], batch[1], batch[2]
    imgs = imgs.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
    return imgs, cl.to(device, non_blocking=True), isred.to(device, non_blocking=True)


# [修复] 参数列表末尾加上了 ohem_ratio=1.0
def train_epoch(model, loader, optimizer, device, dtype, ema, ls, cw, clip=1.0, red_w=0.0,
                focal=0.0, margin=0.0, ohem_ratio=1.0, pairwise_weight=0.0,
                pairwise_margin=0.2):
    model.train()
    tot = tc = tco = tpair = 0.0
    for batch in loader:
        imgs, cl, isred = _move(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=dtype, enabled=device.type == "cuda"):
            clog, colog = model(imgs)
            # [修复] 动态传入 ohem_ratio，而不是写死
            loss, closs, coloss, pairloss = compute_losses(
                clog, colog, cl, isred, ls, cw, red_w, focal, margin, ohem_ratio,
                pairwise_weight, pairwise_margin,
            )
        loss.backward()
        if clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        if ema is not None:
            ema.update(model)
        tot += float(loss.detach()); tc += float(closs.detach()); tco += float(coloss.detach())
        tpair += float(pairloss.detach())
    n = len(loader)
    return tot / n, tc / n, tco / n, tpair / n


@torch.no_grad()
def evaluate(model, loader, device, dtype, ls, cw, red_w=0.0, focal=0.0, margin=0.0,
             pairwise_weight=0.0, pairwise_margin=0.2):
    model.eval()
    tot = tc = tco = tpair = 0.0
    char_ok = color_ok = pos = red_ok = samples = 0
    for batch in loader:
        imgs, cl, isred = _move(batch, device)
        red_strs = batch[3]
        with torch.autocast("cuda", dtype=dtype, enabled=device.type == "cuda"):
            clog, colog = model(imgs)
            # eval阶段，需要全量样本验证，所以 OHEM 设为默认的 1.0
            loss, closs, coloss, pairloss = compute_losses(
                clog, colog, cl, isred, ls, cw, red_w, focal, margin, 1.0,
                pairwise_weight, pairwise_margin,
            )
        tot += float(loss.detach()); tc += float(closs.detach()); tco += float(coloss.detach())
        tpair += float(pairloss.detach())
        cpred = clog.argmax(-1); colorpred = (colog > 0).long()
        char_ok += (cpred == cl).sum().item()
        color_ok += (colorpred == isred.long()).sum().item()
        pos += cl.numel()
        for cp, rp, true_red in zip(cpred, colorpred, red_strs):
            pred = "".join(IDX_TO_CHAR[c.item()] for c, r in zip(cp, rp) if r)
            red_ok += int(pred == true_red)
        samples += imgs.shape[0]
    n = len(loader)
    return {"loss": tot / n, "char_loss": tc / n, "color_loss": tco / n,
            "pair_loss": tpair / n,
            "char_acc": char_ok / pos, "color_acc": color_ok / pos, "red_acc": red_ok / samples}
