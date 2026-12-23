"""YOLO26s-OBB 的卷积、特征融合与注意力。模块名与权重中的层级保持一致。"""

import torch
from torch import nn


class Conv(nn.Module):
    """本版本使用 SiLU 和训练时保存的 BN 统计量。"""

    def __init__(self, cin, cout, kernel=1, stride=1, groups=1, activate=True):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, kernel, stride, kernel // 2, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(cout, eps=0.001, momentum=0.03)
        self.act = nn.SiLU() if activate else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DWConv(Conv):
    """分类分支逐通道卷积。"""

    def __init__(self, channels):
        super().__init__(channels, channels, 3, groups=channels)


class Bottleneck(nn.Module):
    """两次空间卷积后叠加输入。"""

    def __init__(self, channels, hidden):
        super().__init__()
        self.cv1 = Conv(channels, hidden, 3)
        self.cv2 = Conv(hidden, channels, 3)
        self.add = True

    def forward(self, x):
        return x + self.cv2(self.cv1(x))


class C3k(nn.Module):
    """两路分流，第一路经两个等宽残差块，拼接后恢复通道。"""

    def __init__(self, channels):
        super().__init__()
        hidden = channels // 2
        self.cv1 = Conv(channels, hidden)
        self.cv2 = Conv(channels, hidden)
        self.cv3 = Conv(2 * hidden, channels)
        self.m = nn.Sequential(Bottleneck(hidden, hidden), Bottleneck(hidden, hidden))

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), dim=1))


class Attention(nn.Module):
    """沿空间位置计算多头注意力，位置分支取加权前的值张量。"""

    def __init__(self, channels):
        super().__init__()
        self.head_dim = 64
        self.num_heads = channels // self.head_dim
        self.key_dim = self.head_dim // 2
        self.scale = self.key_dim ** -0.5
        self.qkv = Conv(channels, 2 * channels, activate=False)
        self.proj = Conv(channels, channels, activate=False)
        self.pe = Conv(channels, channels, 3, groups=channels, activate=False)

    def forward(self, x):
        n, c, h, w = x.shape
        k = self.key_dim
        # 每个头的通道顺序依次为查询、键、值。
        qkv = self.qkv(x).reshape(n, self.num_heads, 2 * k + self.head_dim, h * w)
        query, key, value = qkv.split((k, k, self.head_dim), dim=2)
        weights = ((query.transpose(2, 3) @ key) * self.scale).softmax(dim=-1)
        attended = (value @ weights.transpose(2, 3)).reshape(n, c, h, w)
        return self.proj(attended + self.pe(value.reshape(n, c, h, w)))


class PSABlock(nn.Module):
    """注意力和逐点前馈各保留一次残差。"""

    def __init__(self, channels):
        super().__init__()
        self.attn = Attention(channels)
        self.ffn = nn.Sequential(Conv(channels, channels * 2), Conv(channels * 2, channels, activate=False))
        self.add = True

    def forward(self, x):
        x = x + self.attn(x)
        return x + self.ffn(x)


class C3k2(nn.Module):
    """分流后保留两个输入分片，并拼入内部模块的结果。"""

    def __init__(self, cin, cout, variant="c3k"):
        super().__init__()
        self.c = c = cout // (4 if variant == "basic" else 2)
        self.cv1 = Conv(cin, 2 * c)
        self.cv2 = Conv(3 * c, cout)
        if variant == "basic":
            inner = Bottleneck(c, c // 2)
        elif variant == "c3k":
            inner = C3k(c)
        elif variant == "attention":
            inner = nn.Sequential(Bottleneck(c, c // 2), PSABlock(c))
        else:
            raise ValueError(f"不支持的 C3k2 分支 {variant}")
        self.m = nn.ModuleList([inner])

    def forward(self, x):
        left, right = self.cv1(x).split(self.c, dim=1)
        return self.cv2(torch.cat((left, right, self.m[0](right)), dim=1))


class SPPF(nn.Module):
    """三次串联池化的特征与原分支拼接，投影后加输入残差。"""

    def __init__(self, channels):
        super().__init__()
        self.cv1 = Conv(channels, channels // 2, activate=False)
        self.cv2 = Conv(2 * channels, channels)
        self.m = nn.MaxPool2d(5, stride=1, padding=2)
        self.n = 3
        self.add = True

    def forward(self, x):
        levels = [self.cv1(x)]
        for _ in range(self.n):
            levels.append(self.m(levels[-1]))
        return x + self.cv2(torch.cat(levels, dim=1))


class C2PSA(nn.Module):
    """只对后一半通道做空间注意力。"""

    def __init__(self, channels):
        super().__init__()
        self.c = channels // 2
        self.cv1 = Conv(channels, channels)
        self.cv2 = Conv(channels, channels)
        self.m = nn.Sequential(PSABlock(self.c))

    def forward(self, x):
        left, right = self.cv1(x).split(self.c, dim=1)
        return self.cv2(torch.cat((left, self.m(right)), dim=1))


class Concat(nn.Module):
    """按保存的来源顺序沿通道拼接。"""

    def __init__(self):
        super().__init__()
        self.d = 1

    def forward(self, values):
        return torch.cat(values, dim=self.d)
