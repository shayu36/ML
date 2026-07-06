"""CharColorNet v3：颜色先行 + 多尺度局部/全局 + 遮挡感知自适应。

思路：
  - 全局流(/16, 大感受野)：看整字形状，适合未遮挡字符。
  - 局部流(/8, 小感受野)：保留局部关键笔画(横/钩/缺口)，遮挡下仍幸存。
  - 遮挡门控：由颜色前端边界密度估遮挡程度，遮挡越重 -> 局部流权重越高(可学习)。
  - 注意力头同时读全局+局部 token，每字符自适应选信息源(干净用全局, 遮挡靠局部)。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ConvBNAct, ResBlock
from .color import ColorFrontend
from .config import NUM_CLASSES, NUM_CHARS


def _make_stage(cin, cout, nb, dropout):
    blk = [ResBlock(cin, cout, stride=2, dropout=dropout)]
    blk += [ResBlock(cout, cout, stride=1, dropout=dropout) for _ in range(nb - 1)]
    return nn.Sequential(*blk)


class CharColorNet(nn.Module):
    def __init__(self, img_h=96, img_w=384, widths=(48, 96, 192, 320),
                 blocks=(2, 2, 3, 3), hidden=384, nhead=6, layers=3, dropout=0.1):
        super().__init__()
        self.color = ColorFrontend(out_ch=widths[0])
        self.stem = ConvBNAct(widths[0], widths[0], 3, 2)      # /2
        self.stage0 = _make_stage(widths[0], widths[1], blocks[1], dropout)  # /4
        self.stage1 = _make_stage(widths[1], widths[2], blocks[2], dropout)  # /8  局部
        self.stage2 = _make_stage(widths[2], widths[3], blocks[3], dropout)  # /16 全局
        local_dim, global_dim = widths[2], widths[3]

        # 遮挡门控：边界密度越高(遮挡重) -> 局部特征加权越高
        self.occ_gate = nn.Conv2d(1, local_dim, 1)
        self.w_occ = nn.Parameter(torch.tensor(0.5))
        # 全局流红度门控(绝对红/脑补加权)
        self.red_gate = nn.Conv2d(1, global_dim, 1)

        self.proj_local = nn.Linear(local_dim, hidden)
        self.proj_global = nn.Linear(global_dim, hidden)

        with torch.no_grad():
            f, _ = self.color(torch.zeros(1, 3, img_h, img_w))
            f = self.stage0(self.stem(f))
            fl = self.stage1(f)
            fg = self.stage2(fl)
        self.nL, self.nG = fl.shape[2] * fl.shape[3], fg.shape[2] * fg.shape[3]
        self.feat_dim = global_dim
        self.n_tokens = self.nL + self.nG

        self.pos_local = nn.Parameter(torch.randn(1, self.nL, hidden) * 0.02)
        self.pos_global = nn.Parameter(torch.randn(1, self.nG, hidden) * 0.02)
        self.type_local = nn.Parameter(torch.randn(1, 1, hidden) * 0.02)
        self.type_global = nn.Parameter(torch.randn(1, 1, hidden) * 0.02)
        self.queries = nn.Parameter(torch.randn(1, NUM_CHARS, hidden) * 0.02)

        dec = nn.TransformerDecoderLayer(hidden, nhead, hidden * 4, dropout,
                                         activation="gelu", batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec, layers)
        self.norm = nn.LayerNorm(hidden)
        self.char_head = nn.Linear(hidden, NUM_CLASSES)
        self.color_head = nn.Linear(hidden, 1)
        self._init_weights()

    def _init_weights(self):
        for p in (self.pos_local, self.pos_global, self.type_local, self.type_global, self.queries):
            nn.init.normal_(p, std=0.02)
        for m in (self.proj_local, self.proj_global, self.char_head, self.color_head):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, rgb):
        feat, maps = self.color(rgb)
        x = self.stage0(self.stem(feat))
        fl = self.stage1(x)                                    # /8  局部
        fg = self.stage2(fl)                                   # /16 全局
        # 遮挡门控：边界密度 -> 局部加权（遮挡重则局部更重要）
        occ = F.adaptive_avg_pool2d(maps["boundary"], fl.shape[2:])
        fl = fl * (1.0 + F.softplus(self.w_occ) * torch.sigmoid(self.occ_gate(occ)))
        # 全局红度门控（绝对红/脑补加权）
        red = F.adaptive_avg_pool2d(maps["completed"], fg.shape[2:])
        fg = fg * (1.0 + torch.sigmoid(self.red_gate(red)))

        B = rgb.shape[0]
        memL = self.proj_local(fl.flatten(2).permute(0, 2, 1)) + self.pos_local + self.type_local
        memG = self.proj_global(fg.flatten(2).permute(0, 2, 1)) + self.pos_global + self.type_global
        mem = torch.cat([memG, memL], dim=1)                   # 全局+局部 token
        q = self.queries.expand(B, -1, -1)
        out = self.norm(self.decoder(q, mem))
        return self.char_head(out), self.color_head(out).squeeze(-1)
