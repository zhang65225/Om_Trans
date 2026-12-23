"""读取指定版本的 YOLO 对象型权重，逐层核对后仅将参数交给新建的本地网络。"""

import torch
from torch import nn

from . import blocks
from .network import OBB26, OBBModel


def allowed_types():
    """限定历史模块名与本地实现的对应关系，不向环境安装或动态导入训练包。"""
    allowed = [nn.Conv2d, nn.BatchNorm2d, nn.Sequential, nn.ModuleList, nn.SiLU,
               nn.Upsample, nn.Identity, nn.MaxPool2d, torch.Size, set]
    groups = {
        "tasks": (OBBModel,),
        "modules.conv": (blocks.Conv, blocks.DWConv, blocks.Concat),
        "modules.block": (blocks.C3k2, blocks.Bottleneck, blocks.C3k, blocks.SPPF,
                          blocks.C2PSA, blocks.PSABlock, blocks.Attention),
        "modules.head": (OBB26,),
    }
    for module, classes in groups.items():
        for cls in classes:
            allowed.append((cls, f"ultralytics.nn.{module}.{cls.__name__}"))
    return allowed


def compare_graph(saved, local):
    """即使参数形状相同，连接次序、归一化和无参数的运算也可能影响几何结果。"""
    if not isinstance(saved, OBBModel):
        raise ValueError("权重缺少 OBBModel")
    if len(saved.names) != 15 or [saved.names[i] for i in (0, 1)] != ["plane", "ship"]:
        raise ValueError("类别数或飞机、船舶的索引不符")
    if saved.model[-1].stride.tolist() != [8, 16, 32] or saved.yaml["end2end"] is not True:
        raise ValueError("检测头步长或一对一输出配置不符")
    # 同一激活实例可能被多个卷积共享，每条路径都要单独比较。
    expected = dict(local.named_modules(remove_duplicate=False))
    actual = dict(saved.named_modules(remove_duplicate=False))
    if actual.keys() != expected.keys():
        raise ValueError(f"模块路径不符 {sorted(actual.keys() ^ expected.keys())[:5]}")
    attrs = ("i", "f", "c", "add", "n", "d", "nc", "ne", "nl", "reg_max", "num_heads",
             "key_dim", "head_dim", "scale", "kernel_size", "stride", "padding", "dilation",
             "groups", "padding_mode", "eps", "momentum", "mode", "scale_factor",
             "align_corners", "ceil_mode")
    for path, layer in expected.items():
        other = actual[path]
        if type(layer) is not type(other):
            raise ValueError(f"{path} 模块类型不符")
        for key in attrs:
            if key in vars(layer) and vars(other).get(key) != vars(layer)[key]:
                raise ValueError(f"{path}.{key} 不符，期望 {vars(layer)[key]}，得到 {vars(other).get(key)}")
    return len(expected)


def read_state(stream, local):
    """限制反序列化类型及设备，只提取状态字典，不运行保存对象的前向。"""
    with torch.serialization.safe_globals(allowed_types()):
        checkpoint = torch.load(stream, weights_only=True, map_location="cpu")
    saved = checkpoint["model"]
    count = compare_graph(saved, local)
    return saved.state_dict(), count
