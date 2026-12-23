"""TinyCD 双时相推理网络。仅保留训练骨干实际用到的部分，不下载预训练参数。"""

import torch
from torch import nn


def conv_bn(cin, cout, kernel=1, stride=1, groups=1, activate=True):
    """构造 B4 的卷积和归一化，线性投影层省略激活。"""
    layers = [nn.Conv2d(cin, cout, kernel, stride, kernel // 2, groups=groups, bias=False),
              nn.BatchNorm2d(cout)]
    if activate:
        layers.append(nn.SiLU())
    return nn.Sequential(*layers)


class SqueezeExcitation(nn.Module):
    """先汇聚空间信息，再为每个扩展通道生成一个门控值。"""

    def __init__(self, channels, hidden):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, channels, 1)
        self.act = nn.SiLU()

    def forward(self, x):
        scale = self.fc2(self.act(self.fc1(self.pool(x))))
        return x * torch.sigmoid(scale)


class MBConv(nn.Module):
    """B4 倒残差块，推理时没有训练用的随机深度。"""

    def __init__(self, cin, cout, kernel, stride, ratio):
        super().__init__()
        mid = cin * ratio
        layers = [conv_bn(cin, mid)] if ratio != 1 else []
        # SE 的中间通道数取自扩展前的输入通道。
        layers.extend([conv_bn(mid, mid, kernel, stride, groups=mid),
                       SqueezeExcitation(mid, cin // 4), conv_bn(mid, cout, activate=False)])
        self.block = nn.Sequential(*layers)
        self.residual = stride == 1 and cin == cout

    def forward(self, x):
        y = self.block(x)
        return x + y if self.residual else y


def backbone():
    """共享 EfficientNet-B4 的特征层 0～3，输出步长依次为 2、2、4、8。"""
    layers = [conv_bn(3, 48, 3, 2)]
    # 输入、输出、卷积核、首块步长、扩展倍数、重复数。
    for cin, cout, k, stride, ratio, repeats in (
        (48, 24, 3, 1, 1, 2), (24, 32, 3, 2, 6, 4), (32, 56, 5, 2, 6, 4)
    ):
        layers.append(nn.Sequential(MBConv(cin, cout, k, stride, ratio),
                                    *(MBConv(cout, cout, k, 1, ratio) for _ in range(repeats - 1))))
    return nn.ModuleList(layers)


class PixelwiseLinear(nn.Module):
    """逐像素投影，只有最终分类层使用 Sigmoid。"""

    def __init__(self, channels, classify=False):
        super().__init__()
        self._linears = nn.Sequential(*(
            nn.Sequential(nn.Conv2d(cin, cout, 1),
                          nn.Sigmoid() if classify and i == len(channels) - 2 else nn.PReLU())
            for i, (cin, cout) in enumerate(zip(channels, channels[1:]))
        ))

    def forward(self, x):
        return self._linears(x)


class MixingBlock(nn.Module):
    """两期同一通道放入同一卷积分组，分组数等于单期通道数。"""

    def __init__(self, channels):
        super().__init__()
        self._convmix = nn.Sequential(
            nn.Conv2d(2 * channels, channels, 3, padding=1, groups=channels),
            nn.PReLU(), nn.InstanceNorm2d(channels))

    def forward(self, t1, t2):
        # [N,C,2,H,W] 展平为交错的 [N,2C,H,W]，直接沿通道拼接会改变分组。
        return self._convmix(torch.stack((t1, t2), dim=2).flatten(1, 2))


class MixingMask(nn.Module):
    """在原图与两个中间尺度生成单通道掩膜。"""

    def __init__(self, channels):
        super().__init__()
        self._mixing = MixingBlock(channels[0])
        self._linear = PixelwiseLinear(channels)

    def forward(self, t1, t2):
        return self._linear(self._mixing(t1, t2))


class UpMask(nn.Module):
    """先双线性上采样再乘同尺度掩膜，保持训练时的对齐方式。"""

    def __init__(self, cin, cout):
        super().__init__()
        self._upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self._convolution = nn.Sequential(
            nn.Conv2d(cin, cin, 3, padding=1, groups=cin), nn.PReLU(), nn.InstanceNorm2d(cin),
            nn.Conv2d(cin, cout, 1), nn.PReLU(), nn.InstanceNorm2d(cout))

    def forward(self, x, mask):
        return self._convolution(self._upsample(x) * mask)


class TinyCD(nn.Module):
    """两期 RGB 输入共用一套参数。返回原始单通道概率，阈值及掩膜语义由业务处理。"""

    def __init__(self):
        super().__init__()
        self._backbone = backbone()
        self._first_mix = MixingMask((3, 10, 5, 1))
        self._mixing_mask = nn.ModuleList([
            MixingMask((24, 12, 6, 1)), MixingMask((32, 16, 8, 1)), MixingBlock(56)])
        self._up = nn.ModuleList([UpMask(56, 64), UpMask(64, 64), UpMask(64, 32)])
        self._classify = PixelwiseLinear((32, 16, 8, 1), classify=True)

    def forward(self, t1, t2):
        features = [self._first_mix(t1, t2)]
        for i, layer in enumerate(self._backbone):
            t1, t2 = layer(t1), layer(t2)
            if i:
                features.append(self._mixing_mask[i - 1](t1, t2))
        x = features[-1]
        for layer, mask in zip(self._up, reversed(features[:-1])):
            x = layer(x, mask)
        return self._classify(x)
