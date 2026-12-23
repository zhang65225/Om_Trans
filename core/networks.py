"""转换容器内的网络构建与严格权重加载。该模块不运行模型前向。"""

import hashlib
import io

import torch


def load_network(model, path, spec):
    """只解析已核对过摘要的同一份字节，避免静态检查后文件发生变化。"""
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != spec["sha256"]:
        raise ValueError(f"{model} SHA256 不符，拒绝解析")
    stream = io.BytesIO(data)
    if model == "tinycd":
        from models.tinycd.network import TinyCD

        network = TinyCD()
        # 当前权重直接使用 _mixing_mask.2._convmix，没有旧版的多余前缀。
        state = torch.load(stream, map_location="cpu", weights_only=True)
        details = {"backbone": "efficientnet_b4.features[0:4]"}
    elif model == "yolo":
        from models.yolo.checkpoint import read_state
        from models.yolo.network import OBBModel

        network = OBBModel()
        state, count = read_state(stream, network)
        details = {"layers": len(network.model), "module_paths": count, "head": "OBB26",
                   "strides": [8, 16, 32], "classes": network.model[-1].nc}
    else:
        raise ValueError(f"不支持的网络 {model}")
    # 检查完整键集合，防止框架为历史 BN 层自动填充计数器而掩盖缺项。
    expected = network.state_dict()
    if state.keys() != expected.keys():
        raise ValueError(f"{model} 参数或缓冲区名称不符 {sorted(state.keys() ^ expected.keys())[:5]}")
    for name, value in state.items():
        if value.shape != expected[name].shape or value.is_floating_point() != expected[name].is_floating_point():
            raise ValueError(f"{model} {name} 形状或类型不符 {value.shape} {value.dtype}")
    # 将保存的半精度参数复制到新网络的 FP32 参数中，保留整型计数器。
    network.load_state_dict(state, strict=True)
    network.eval()
    details.update(sha256=digest, state_keys=len(state), parameters=sum(p.numel() for p in network.parameters()))
    return network, details
