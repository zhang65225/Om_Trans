"""在转换容器内导出单文件 ONNX，并按配置静态核对图结构、输入输出和算子。"""

from collections import Counter
import hashlib
import json

import onnx


def export_graph(network, spec, target):
    """用固定形状的占位输入跟踪网络并写入 ONNX，不额外运行样本或计时。"""
    import torch

    inputs = tuple(torch.zeros(shape, dtype=torch.float32) for shape in spec["inputs"].values())
    # 当前镜像使用传统导出器。显式关闭 dynamo，不依赖 onnxscript 或 onnx-ir。
    # 参数内嵌在单文件中，图输入按配置顺序传给 forward。
    with torch.no_grad():
        torch.onnx.export(
            network.eval(), inputs, str(target), opset_version=spec["opset"],
            input_names=list(spec["inputs"]), output_names=list(spec["outputs"]),
            dynamo=False, external_data=False, keep_initializers_as_inputs=False,
        )


def check_ports(ports, specs, label):
    """校验有序的 FP32 NCHW 接口。动态维度不能作为本版固定尺寸交付。"""
    names = [port.name for port in ports]
    if names != list(specs):
        raise ValueError(f"{label}名称或顺序不符，实际 {names}，期望 {list(specs)}")
    for port in ports:
        tensor = port.type.tensor_type
        if tensor.elem_type != onnx.TensorProto.FLOAT:
            raise ValueError(f"{port.name} 必须是 FP32 张量")
        shape = [d.dim_value if d.HasField("dim_value") else None for d in tensor.shape.dim]
        if len(shape) != 4 or shape != specs[port.name] or not all(shape):
            raise ValueError(f"{port.name} 维度不符，实际 {shape}，期望 {specs[port.name]}")


def check_graph(data, spec):
    """静态检查模型字节并返回算子统计，不调用推理引擎。"""
    model = onnx.load_model_from_string(data)
    graph = model.graph
    if [(item.domain, item.version) for item in model.opset_import] != [("", spec["opset"])]:
        raise ValueError(f"需要标准 ONNX 算子域和 opset {spec['opset']}")
    if not graph.node or any(node.domain for node in graph.node):
        raise ValueError("空图或含非标准域算子")
    if any(t.external_data or t.data_location == onnx.TensorProto.EXTERNAL for t in graph.initializer):
        raise ValueError("不接受引用外部参数文件的模型")
    check_ports(graph.input, spec["inputs"], "输入")
    check_ports(graph.output, spec["outputs"], "输出")
    # full_check 包含形状推导。另按数据流确认每个输出均依赖全部约定输入，
    # 避免某期影像只出现在签名中，导出时实际被丢弃。
    onnx.checker.check_model(model, full_check=True)
    required = set(spec["inputs"])
    sources = {name: {name} for name in required}
    for node in graph.node:
        parents = set().union(*(sources.get(name, set()) for name in node.input))
        for name in node.output:
            if name:
                sources[name] = parents
    for port in graph.output:
        missing = required - sources.get(port.name, set())
        if missing:
            raise ValueError(f"{port.name} 缺少输入连接 {sorted(missing)}")
    return {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
            "nodes": len(graph.node), "operators": dict(sorted(Counter(n.op_type for n in graph.node).items()))}


def export_model(name, folder, config, weights_root, image_id, version):
    """严格加载选定原件并导出，最后写清单。没有清单的目录不可交给后续阶段。"""
    import torch
    from core.networks import load_network

    spec = json.loads((config / "onnx.json").read_text())[name]
    weight = json.loads((config / "weights.json").read_text())[name]
    target = folder / f"{name}.onnx"
    manifest = folder / "export.json"
    if target.exists() or manifest.exists():
        raise FileExistsError(f"拒绝覆盖已有产物 {folder}")
    network, details = load_network(name, weights_root / weight["file"], weight)
    # 先写临时文件，失败时保留本轮目录用于诊断。
    pending = folder / f"{name}.partial.onnx"
    export_graph(network, spec, pending)
    data = pending.read_bytes()
    if not data:
        raise ValueError("导出文件为空")
    record = {"model": name, "version": version, "image": image_id, "torch": torch.__version__, "onnx": onnx.__version__,
              "dynamo": False, "spec": spec, "weights": details, "file": target.name,
              "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    pending.rename(target)
    with manifest.open("x", encoding="utf-8") as output:
        json.dump(record, output, ensure_ascii=False, indent=2)
        output.write("\n")
    return record


def check_model(name, folder, config, image_id, version):
    """独立核验导出来源、文件摘要和当前接口，检查时只读挂载产物和配置。"""
    record = json.loads((folder / "export.json").read_text())
    spec = json.loads((config / "onnx.json").read_text())[name]
    weight = json.loads((config / "weights.json").read_text())[name]
    filename = f"{name}.onnx"
    if (record["version"] != version or record["model"] != name or record["file"] != filename or record["image"] != image_id
            or record["weights"]["sha256"] != weight["sha256"] or record["spec"] != spec):
        raise ValueError("模型、镜像、权重或接口与导出记录不符")
    data = (folder / filename).read_bytes()
    if len(data) != record["bytes"] or hashlib.sha256(data).hexdigest() != record["sha256"]:
        raise ValueError(f"{filename} 大小或摘要与导出记录不符")
    return {"model": name, "spec": spec, **check_graph(data, spec)}
