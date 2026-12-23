"""容器内离线验证转换依赖，避免加载业务权重或执行模型推理。"""

import hashlib
import inspect
from pathlib import Path
import sys
import zipfile


# 来自 Assets/checksums.sha256，仅适用于现有 CPython 3.11 ARM64 离线包。
WHEEL_SHA256 = "bbd63bf4ebff84c48c50123eba90526cc9f794fe45bc9f5dd07cec19e8c62bce"


def prepare_vendor(wheel, vendor):
    """先检查完整摘要，再从同一个文件句柄解压到本次容器独有的空目录。"""
    with wheel.open("rb") as stream:
        if hashlib.sha256(stream.read()).hexdigest() != WHEEL_SHA256:
            raise ValueError("TorchVision 离线包摘要与清单不符")
        stream.seek(0)
        vendor.mkdir()
        with zipfile.ZipFile(stream) as archive:
            archive.extractall(vendor)


def main():
    """核对 TorchVision 扩展、TinyCD 骨干接口和备用 ONNX 导出路径。"""
    if sys.argv[1:] == ["--installed"]:
        # 候选镜像必须通过固化的 PYTHONPATH 选中 0.24.0，不能从挂载的 wheel 补装。
        vendor = Path("/opt/om_converter/vendor")
    elif len(sys.argv) == 1:
        vendor = Path("/tmp/vendor")
        prepare_vendor(Path("/torchvision.whl"), vendor)
        sys.path.insert(0, str(vendor))
    else:
        raise SystemExit("仅支持无参数离线包检查或 --installed 镜像检查")
    import torch
    import torch.onnx
    import torchvision
    from torchvision.extension import _assert_has_ops
    from torch.onnx import utils

    print("TORCH", torch.__version__, "TORCHVISION", torchvision.__version__, torchvision.__file__)
    if (not Path(torchvision.__file__).resolve().is_relative_to(vendor)
            or torchvision.__version__.split("+")[0] != "0.24.0"):
        raise RuntimeError(f"应从 {vendor} 导入 TorchVision 0.24.0")
    if torch.__version__.split("+")[0] != "2.9.0" or "torch_npu" in sys.modules:
        raise RuntimeError("请核对基础镜像中的 Torch 版本及后端自动加载设置")
    _assert_has_ops()
    if not callable(torchvision.models.efficientnet_b4):
        raise RuntimeError("缺少 TinyCD 所需的 EfficientNet-B4 构建入口")
    print("TORCHVISION_OPS_OK")
    # 当前基础镜像未安装 onnxscript 和 onnx-ir。此处只检查可显式选用的传统接口，
    # 两个网络能否实际导出和编译须在后续按模型验证。
    if "dynamo" not in inspect.signature(torch.onnx.export).parameters or not callable(utils.export):
        raise RuntimeError("请核对 torch.onnx.export 的 dynamo 参数和传统导出接口")
    print("EXPORT_DEPS_OK")


if __name__ == "__main__":
    main()
