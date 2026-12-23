"""YOLO26s-OBB 的 24 个主模块和三路原始检测输出。"""

from copy import deepcopy

import torch
from torch import nn

from .blocks import C2PSA, C3k2, Concat, Conv, DWConv, SPPF


def regression(cin, outputs):
    """回归四边距离或角度，两种分支均使用 32 个中间通道。"""
    return nn.Sequential(Conv(cin, 32, 3), Conv(32, 32, 3), nn.Conv2d(32, outputs, 1))


def classification(cin, classes):
    """每次逐通道卷积后通过逐点卷积混合通道。"""
    return nn.Sequential(nn.Sequential(DWConv(cin), Conv(cin, 128)),
                         nn.Sequential(DWConv(128), Conv(128, 128)),
                         nn.Conv2d(128, classes, 1))


class OBB26(nn.Module):
    """保留两套分支参与严格加载。业务导出只使用一对一分支。"""

    def __init__(self, classes=15, channels=(128, 256, 512)):
        super().__init__()
        self.nc, self.ne, self.reg_max = classes, 1, 1
        self.nl = len(channels)
        self.cv2 = nn.ModuleList(regression(c, 4) for c in channels)
        self.cv3 = nn.ModuleList(classification(c, classes) for c in channels)
        # reg_max 为 1，保存的 DFL 是恒等层。保留该无参模块以校验检测头结构。
        self.dfl = nn.Identity()
        self.cv4 = nn.ModuleList(regression(c, self.ne) for c in channels)
        self.one2one_cv2 = deepcopy(self.cv2)
        self.one2one_cv3 = deepcopy(self.cv3)
        self.one2one_cv4 = deepcopy(self.cv4)

    def forward(self, features):
        # 每路依次给出四边距离、15 个类别的原始分数和一个弧度角。
        # 阈值、解码和坐标复原交给 RDC300I，模型中不做 top-k。
        return tuple(torch.cat((self.dfl(self.one2one_cv2[i](x)), self.one2one_cv3[i](x),
                                self.one2one_cv4[i](x)), dim=1)
                     for i, x in enumerate(features))


class OBBModel(nn.Module):
    """各层同时声明输入来源和运算，-1 取上层，其他数字引用绝对层号。"""

    def __init__(self):
        super().__init__()
        # 主干 0～10。第 4、6、10 层为三个尺度的横向连接。
        layers = [
            (-1, Conv(3, 32, 3, 2)), (-1, Conv(32, 64, 3, 2)),
            (-1, C3k2(64, 128, "basic")), (-1, Conv(128, 128, 3, 2)),
            (-1, C3k2(128, 256, "basic")), (-1, Conv(256, 256, 3, 2)),
            (-1, C3k2(256, 256)), (-1, Conv(256, 512, 3, 2)),
            (-1, C3k2(512, 512)), (-1, SPPF(512)), (-1, C2PSA(512)),
            # 11～16 自顶向下融合，17～22 下采样后再次融合。
            (-1, nn.Upsample(scale_factor=2, mode="nearest")), ([-1, 6], Concat()),
            (-1, C3k2(768, 256)), (-1, nn.Upsample(scale_factor=2, mode="nearest")),
            ([-1, 4], Concat()), (-1, C3k2(512, 128)), (-1, Conv(128, 128, 3, 2)),
            ([-1, 13], Concat()), (-1, C3k2(384, 256)), (-1, Conv(256, 256, 3, 2)),
            ([-1, 10], Concat()), (-1, C3k2(768, 512, "attention")),
            # 检测头输入 P3、P4、P5，步长为 8、16、32。
            ([16, 19, 22], OBB26()),
        ]
        self.model = nn.Sequential()
        for index, (source, layer) in enumerate(layers):
            layer.i, layer.f = index, source
            self.model.append(layer)

    def forward(self, images):
        outputs = []
        x = images
        for layer in self.model:
            if isinstance(layer.f, list):
                x = [outputs[i] for i in layer.f]
            elif layer.f != -1:
                x = outputs[layer.f]
            x = layer(x)
            outputs.append(x)
        return x
