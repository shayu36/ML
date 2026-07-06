"""CharColorNet v4：检测-裁剪-识别 + 逐字符局部判别 + 遮挡自适应融合。

在 v3(颜色前端 + 多尺度主干 + 注意力头)基础上：
  - 每个 query 额外预测字符位置 (cx,cy)（无框标注，靠识别损失隐式学；左到右先验初始化）。
  - 用 (cx,cy) 从高分辨率特征图 grid_sample 裁出该字符小块。
  - 小型局部 CNN 对每个小块做精细识别（逐字符独立，不再 holistic 池化）。
  - 最终 = 全局头 + 遮挡门控 × 局部头（遮挡越重，局部头权重越大）。
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ConvBNAct, ResBlock
from .color import ColorFrontend
from .config import NUM_CLASSES, NUM_CHARS


def _stage(cin, cout, nb, dropout):
    blk = [ResBlock(cin, cout, stride=2, dropout=dropout)]
    blk += [ResBlock(cout, cout, stride=1, dropout=dropout) for _ in range(nb - 1)]
    return nn.Sequential(*blk)


def crop_patches(feat, coords, P, scale):
    """feat (B,C,H,W); coords (B,N,2) in [0,1]; -> (B*N, C, P, P)。
    逐 query 循环 grid_sample，避免把整图复制 B×N 份(省显存)。"""
    B, C, H, W = feat.shape
    N = coords.shape[1]
    lin = torch.linspace(-1, 1, P, device=feat.device) * scale
    gy, gx = torch.meshgrid(lin, lin, indexing="ij")  # (P,P)
    patches = []
    for i in range(N):
        cx = coords[:, i, 0] * 2 - 1                  # (B,)
        cy = coords[:, i, 1] * 2 - 1
        gxi = gx.view(1, P, P) + cx.view(B, 1, 1)
        gyi = gy.view(1, P, P) + cy.view(B, 1, 1)
        grid = torch.stack([gxi, gyi], dim=-1)        # (B,P,P,2)
        patches.append(F.grid_sample(feat, grid, align_corners=False, padding_mode="border"))
    return torch.stack(patches, dim=1).reshape(B * N, C, P, P)


class LocalHead(nn.Module):
    """小型局部 CNN：对每个字符块提精细特征 -> char logits。"""

    def __init__(self, cin, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            ConvBNAct(cin, hidden, 3, 1),
            ResBlock(hidden, hidden, 1, dropout=0.0),
            ConvBNAct(hidden, hidden, 3, 1),
        )
        self.fc = nn.Linear(hidden, NUM_CLASSES)

    def forward(self, patches):                      # (M, cin, P, P)
        h = self.net(patches).mean(dim=(2, 3))       # GAP
        return self.fc(h)                            # (M, 36)


class CharColorNet4(nn.Module):
    def __init__(self, img_h=128, img_w=448, widths=(48, 96, 192, 320),
                 blocks=(2, 2, 3, 3), hidden=384, nhead=6, layers=3, dropout=0.1,
                 patch=16, crop_scale=0.16):
        super().__init__()
        self.color = ColorFrontend(out_ch=widths[0])
        self.stem = ConvBNAct(widths[0], widths[0], 3, 2)      # /2
        self.stage0 = _stage(widths[0], widths[1], blocks[1], dropout)  # /4  裁剪源(高分辨率)
        self.stage1 = _stage(widths[1], widths[2], blocks[2], dropout)  # /8  局部
        self.stage2 = _stage(widths[2], widths[3], blocks[3], dropout)  # /16 全局
        crop_dim, local_dim, global_dim = widths[1], widths[2], widths[3]

        self.occ_gate = nn.Conv2d(1, local_dim, 1)
        self.w_occ = nn.Parameter(torch.tensor(0.5))
        self.red_gate = nn.Conv2d(1, global_dim, 1)
        self.proj_local = nn.Linear(local_dim, hidden)
        self.proj_global = nn.Linear(global_dim, hidden)

        with torch.no_grad():
            f, _ = self.color(torch.zeros(1, 3, img_h, img_w))
            x0 = self.stage0(self.stem(f))
            fl = self.stage1(x0)
            fg = self.stage2(fl)
        self.nL, self.nG = fl.shape[2] * fl.shape[3], fg.shape[2] * fg.shape[3]
        self.feat_dim, self.n_tokens = global_dim, self.nL + self.nG

        self.pos_local = nn.Parameter(torch.randn(1, self.nL, hidden) * 0.02)
        self.pos_global = nn.Parameter(torch.randn(1, self.nG, hidden) * 0.02)
        self.type_local = nn.Parameter(torch.randn(1, 1, hidden) * 0.02)
        self.type_global = nn.Parameter(torch.randn(1, 1, hidden) * 0.02)
        self.queries = nn.Parameter(torch.randn(1, NUM_CHARS, hidden) * 0.02)
        dec = nn.TransformerDecoderLayer(hidden, nhead, hidden * 4, dropout,
                                         activation="gelu", batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec, layers)
        self.norm = nn.LayerNorm(hidden)

        self.char_head = nn.Linear(hidden, NUM_CLASSES)      # 全局(holistic)头
        self.color_head = nn.Linear(hidden, 1)
        self.coord_head = nn.Linear(hidden, 2)               # 预测 (cx,cy)
        self.local_head = LocalHead(crop_dim)                # 局部头
        self.w_local = nn.Parameter(torch.tensor(0.5))       # 局部头基础权重

        self.patch, self.crop_scale = patch, crop_scale
        # 左到右先验：query#i 初始 cx≈(i+0.5)/N, cy≈0.5
        prior = torch.zeros(1, NUM_CHARS, 2)
        for i in range(NUM_CHARS):
            prior[0, i, 0] = math.log(((i + 0.5) / NUM_CHARS) / (1 - (i + 0.5) / NUM_CHARS))
        self.register_buffer("coord_prior", prior)
        self._init_weights()

    def _init_weights(self):
        for p in (self.pos_local, self.pos_global, self.type_local, self.type_global, self.queries):
            nn.init.normal_(p, std=0.02)
        for m in (self.proj_local, self.proj_global, self.char_head, self.color_head):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
        # 定位头零初始化：初始 coords = sigmoid(prior) = 左到右铺开，从先验学偏移(STN 稳定性)
        nn.init.zeros_(self.coord_head.weight)
        nn.init.zeros_(self.coord_head.bias)

    def forward(self, rgb, return_coords=False):
        feat, maps = self.color(rgb)
        x0 = self.stage0(self.stem(feat))                    # /4  裁剪源
        fl = self.stage1(x0)                                 # /8
        fg = self.stage2(fl)                                 # /16
        occ = F.adaptive_avg_pool2d(maps["boundary"], fl.shape[2:])
        fl = fl * (1.0 + F.softplus(self.w_occ) * torch.sigmoid(self.occ_gate(occ)))
        red = F.adaptive_avg_pool2d(maps["completed"], fg.shape[2:])
        fg = fg * (1.0 + torch.sigmoid(self.red_gate(red)))

        B = rgb.shape[0]
        memL = self.proj_local(fl.flatten(2).permute(0, 2, 1)) + self.pos_local + self.type_local
        memG = self.proj_global(fg.flatten(2).permute(0, 2, 1)) + self.pos_global + self.type_global
        mem = torch.cat([memG, memL], dim=1)
        out = self.norm(self.decoder(self.queries.expand(B, -1, -1), mem))  # (B,5,hidden)

        global_char = self.char_head(out)                    # (B,5,36)
        color = self.color_head(out).squeeze(-1)             # (B,5)
        coords = torch.sigmoid(self.coord_head(out) + self.coord_prior)     # (B,5,2)

        # 裁剪高分辨率块 -> 局部头
        patches = crop_patches(x0, coords, self.patch, self.crop_scale)     # (B*5, crop_dim, P, P)
        local_char = self.local_head(patches).view(B, NUM_CHARS, NUM_CLASSES)

        # 遮挡门控融合：遮挡(boundary)在该字符位置越高 -> 局部头权重越大
        occ_at = F.grid_sample(
            maps["boundary"], (coords * 2 - 1).unsqueeze(2), align_corners=False
        ).view(B, NUM_CHARS)                                 # (B,5) 每字符处遮挡强度
        gate = F.softplus(self.w_local) * (0.5 + occ_at).clamp(0, 2).unsqueeze(-1)
        char_logits = global_char + gate * local_char

        if return_coords:
            return char_logits, color, coords
        return char_logits, color
