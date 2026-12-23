"""在转换容器内静态检查输入并编译测试图或指定模型，向宿主输出 OM 和编译记录。"""

import argparse
from pathlib import Path
import sys

import onnx
from onnx import TensorProto, helper

from core.artifacts import MODELS
from core.atc import compile_graph
from core.onnx_graph import check_graph, check_model


def make_smoke_graph(folder):
    """构造固定三通道 16×16 的 ReLU 小图，验证工具链，不使用真实输入或模型权重。"""
    dims = [1, 3, 16, 16]
    spec = {"inputs": {"image": dims}, "outputs": {"result": dims}, "opset": 13}
    node = helper.make_node("Relu", ["image"], ["result"])
    graph = helper.make_graph([node], "atc_smoke",
                              [helper.make_tensor_value_info("image", TensorProto.FLOAT, dims)],
                              [helper.make_tensor_value_info("result", TensorProto.FLOAT, dims)])
    # 对齐 opset 13 所需的 IR 版本，避免把当前 ONNX 库的最新 IR 引入编译自测。
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=7)
    source = folder / "smoke.onnx"
    data = model.SerializeToString()
    info = {"model": "smoke", "spec": spec, **check_graph(data, spec)}
    with source.open("xb") as stream:
        stream.write(data)
    return source, info


def main():
    """自测文件独立存放。正式编译前重新检查只读挂载的 ONNX 和导出清单。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("smoke", *MODELS))
    parser.add_argument("image_id")
    parser.add_argument("version")
    args = parser.parse_args()
    folder = Path("/output")
    try:
        if args.model == "smoke":
            source, info = make_smoke_graph(folder)
        else:
            config = Path(__file__).resolve().parents[1] / "config"
            source = Path("/artifact") / f"{args.model}.onnx"
            info = check_model(args.model, source.parent, config, args.image_id, args.version)
        print("ATC_INPUT_OK", args.model, info["sha256"])
        result = compile_graph(source, info, folder, args.image_id, args.version)
    except Exception as exc:
        print("ATC_FAILED", args.model, type(exc).__name__, exc, file=sys.stderr)
        return 1
    marker = "ATC_SMOKE_OK" if args.model == "smoke" else "ATC_COMPILE_OK"
    print(marker, args.model, f"bytes={result['bytes']}", f"sha256={result['sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
