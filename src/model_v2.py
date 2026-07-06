"""CharColorNet v2：颜色先行 + 差异化权重 + 脑补，再做字符识别。

颜色前端(红度/边界/绝对红/脑补) -> 卷积主干(/16,小字符细节) ->
差异化红度门控(绝对红&脑补权重高, 交界处权重低) -> 5-query 注意力头
(聚合被切断的字符碎片) -> char/color 双头。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ConvBNAct, ResBlock
from .color import ColorFrontend
from .config import NUM_CLASSES, NUM_CHARS


class CharColorNetV2(nn.Module):
    def __init__(self, img_h=96, img_w=384, widths=(48, 96, 192, 320),
                 blocks=(2, 2, 3, 3), hidden=384, nhead=6, layers=3, dropout=0.1):
        super().__init__()
        self.color = ColorFrontend(out_ch=widths[0])
        self.stem = ConvBNAct(widths[0], widths[0], 3, 2)  # /2
        stages, cur = [], widths[0]
        for c, nb in zip(widths[1:], blocks[1:]):
            blk = [ResBlock(cur, c, stride=2, dropout=dropout)]
            blk += [ResBlock(c, c, stride=1, dropout=dropout) for _ in range(nb - 1)]
            stages.append(nn.Sequential(*blk))
            cur = c
        self.stages = nn.Sequential(*stages)
        feat_dim = cur

        # 差异化红度门控：绝对红/脑补 -> 高权重门；交界处 -> 低权重门（用户先验）
        self.g_red = nn.Conv2d(2, feat_dim, 1)   # 输入 [completed, pure_red]
        self.g_bnd = nn.Conv2d(1, feat_dim, 1)   # 输入 [boundary]
        self.w_red = nn.Parameter(torch.tensor(1.0))   # 绝对红权重(高)
        self.w_bnd = nn.Parameter(torch.tensor(0.3))   # 交界处权重(低)

        with torch.no_grad():
            f, _ = self.color(torch.zeros(1, 3, img_h, img_w))
            f = self.stages(self.stem(f))
        self.feat_dim = feat_dim
        self.n_tokens = f.shape[2] * f.shape[3]

        self.input_proj = nn.Linear(feat_dim, hidden)
        self.mem_pos = nn.Parameter(torch.randn(1, self.n_tokens, hidden) * 0.02)
        self.queries = nn.Parameter(torch.randn(1, NUM_CHARS, hidden) * 0.02)
        dec = nn.TransformerDecoderLayer(hidden, nhead, hidden * 4, dropout,
                                         activation="gelu", batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec, layers)
        self.norm = nn.LayerNorm(hidden)
        self.char_head = nn.Linear(hidden, NUM_CLASSES)
        self.color_head = nn.Linear(hidden, 1)
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.mem_pos, std=0.02)
        nn.init.normal_(self.queries, std=0.02)
        for m in (self.input_proj, self.char_head, self.color_head):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, rgb):
        feat, maps = self.color(rgb)
        x = self.stages(self.stem(feat))                       # (B,Cf,h,w)
        hw = x.shape[2:]
        red_hi = torch.cat([F.adaptive_avg_pool2d(maps["completed"], hw),
                            F.adaptive_avg_pool2d(maps["pure_red"], hw)], dim=1)
        bnd_lo = F.adaptive_avg_pool2d(maps["boundary"], hw)
        gate = (1.0
                + F.softplus(self.w_red) * torch.sigmoid(self.g_red(red_hi))
                + F.softplus(self.w_bnd) * torch.sigmoid(self.g_bnd(bnd_lo)))
        x = x * gate                                           # 绝对红区加权更高
        mem = x.flatten(2).permute(0, 2, 1)
        mem = self.input_proj(mem) + self.mem_pos
        q = self.queries.expand(x.shape[0], -1, -1)
        out = self.norm(self.decoder(q, mem))
        return self.char_head(out), self.color_head(out).squeeze(-1)
