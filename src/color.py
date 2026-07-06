"""颜色前端 v2：把"先处理颜色 + 差异化权重 + 联想脑补"做成可训练模块。

- 可学习红度 red：1x1 卷积(可学习阈值) + sigmoid。
- 边界 boundary：对 red 做 Sobel，得红/非红交界（干扰最强、可信度低）。
- 绝对红 pure_red = red * (1 - boundary)：红色笔画内部，远离交界，最可信。
- 脑补 completed：膨胀卷积在 pure_red 上跨细线缺口重连笔画（联想被切断的字符）。
输出富含颜色引导的特征 + 各颜色图(供主干差异化门控)。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ConvBNAct


class ColorFrontend(nn.Module):
    def __init__(self, out_ch=48):
        super().__init__()
        self.red_logit = nn.Conv2d(3, 1, 1)  # 可学习红度（阈值）
        kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
        self.register_buffer("kx", kx.view(1, 1, 3, 3))
        self.register_buffer("ky", kx.t().contiguous().view(1, 1, 3, 3))
        # 脑补/补全：膨胀卷积跨缺口重连红色笔画（联想被干扰线切断的字符）
        self.complete = nn.Sequential(
            ConvBNAct(3, 24, 3, 1),
            ConvBNAct(24, 24, 3, 1, dilation=2),
            ConvBNAct(24, 24, 3, 1, dilation=3),
            nn.Conv2d(24, 1, 1),
        )
        # 输入: RGB(3)+red(1)+boundary(1)+pure_red(1)+completed(1) = 7
        self.proj = nn.Sequential(
            ConvBNAct(7, out_ch, 3, 1),
            ConvBNAct(out_ch, out_ch, 3, 1),
        )

    def forward(self, rgb):
        """rgb (B,3,H,W) in [0,1] -> (feat, maps dict)。"""
        red = torch.sigmoid(self.red_logit(rgb))                 # 红度
        gx = F.conv2d(red, self.kx, padding=1)
        gy = F.conv2d(red, self.ky, padding=1)
        bnd = torch.sqrt(gx * gx + gy * gy + 1e-6)
        bnd = bnd / (bnd.amax(dim=(2, 3), keepdim=True) + 1e-6)  # 归一化到 0~1
        pure_red = red * (1.0 - bnd).clamp(0, 1)                  # 绝对红（内部）
        completed = torch.sigmoid(self.complete(torch.cat([red, pure_red, bnd], dim=1)))
        x = torch.cat([rgb, red, bnd, pure_red, completed], dim=1)
        feat = self.proj(x)
        return feat, {"red": red, "boundary": bnd, "pure_red": pure_red, "completed": completed}
