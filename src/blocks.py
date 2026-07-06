"""自研卷积构件（仅用 torch.nn 基础算子，无预训练）。"""
import torch
import torch.nn as nn


class ConvBNAct(nn.Sequential):
    """Conv -> BN -> SiLU。支持 dilation（膨胀卷积，用于跨缺口"脑补"）。"""

    def __init__(self, cin, cout, k=3, s=1, p=None, act=True, groups=1, dilation=1):
        if p is None:
            p = (k // 2) * dilation
        layers = [nn.Conv2d(cin, cout, k, s, p, dilation=dilation, groups=groups, bias=False),
                  nn.BatchNorm2d(cout)]
        if act:
            layers.append(nn.SiLU(inplace=True))
        super().__init__(*layers)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation 通道注意力。"""

    def __init__(self, c, r=8):
        super().__init__()
        mid = max(4, c // r)
        self.fc1 = nn.Conv2d(c, mid, 1)
        self.fc2 = nn.Conv2d(mid, c, 1)

    def forward(self, x):
        s = x.mean(dim=(2, 3), keepdim=True)
        s = torch.sigmoid(self.fc2(torch.relu(self.fc1(s))))
        return x * s


class ResBlock(nn.Module):
    """残差块 + 可选 SE，stride 下采样。"""

    def __init__(self, cin, cout, stride=1, se=True, dropout=0.0):
        super().__init__()
        self.conv1 = ConvBNAct(cin, cout, 3, stride)
        self.conv2 = ConvBNAct(cout, cout, 3, 1, act=False)
        self.se = SEBlock(cout) if se else nn.Identity()
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.act = nn.SiLU(inplace=True)
        self.short = (nn.Identity() if (stride == 1 and cin == cout)
                      else ConvBNAct(cin, cout, 1, stride, p=0, act=False))

    def forward(self, x):
        out = self.se(self.conv2(self.conv1(x)))
        return self.act(self.drop(out) + self.short(x))
