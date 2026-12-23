"""在临时容器内检查已有工具链，不读权重、不编译或执行模型。"""

from importlib import metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys


# 对应首版容器内的实际目录，避免只检查 latest 名称而遗漏版本变化。
CANN = Path("/usr/local/Ascend/cann-8.5.1")
# 宿主只读提供的板厂驱动库。只调整 ATC 子进程，不改导出工具的模块或动态库来源。
DRIVER = Path("/usr/local/Ascend/driver/lib64")


def check_atc():
    """核对镜像的 CANN 来源、ONNX 插件和 ATC 帮助命令。"""
    atc = shutil.which("atc")
    if not atc or not Path(atc).resolve().is_relative_to(CANN):
        raise RuntimeError(f"ATC 不在 {CANN} 内，实际路径为 {atc}")
    opp = Path(os.environ["ASCEND_OPP_PATH"]).resolve()
    plugin = opp / "built-in/framework/onnx/libops_all_onnx_plugin.so"
    print("ATC", Path(atc).resolve(), "OPP", opp)
    if not opp.is_relative_to(CANN) or not plugin.is_file() or not plugin.stat().st_size:
        raise RuntimeError(f"请核对 CANN 算子包和 ONNX 插件 {plugin}")
    hal = DRIVER / "libascend_hal.so"
    if not hal.is_file() or not os.access(hal, os.R_OK) or not hal.stat().st_size:
        raise RuntimeError(f"请核对宿主驱动库及其只读挂载 {hal}")
    # 优先解析本板 HAL 及其依赖，保留镜像原有的 CANN 和算子库搜索路径。
    env = os.environ.copy()
    previous = env.get("LD_LIBRARY_PATH")
    env["LD_LIBRARY_PATH"] = str(DRIVER) + (os.pathsep + previous if previous else "")
    # --help 只验证进程能启动，保留错误摘要，避免打印完整参数表。超时仅适用于帮助命令。
    result = subprocess.run([atc, "--help"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors="replace", timeout=60)
    if result.returncode or "--soc_version" not in result.stdout:
        raise RuntimeError(f"ATC 帮助检查失败，退出码 {result.returncode}\n{result.stdout[:1600]}")
    print("ATC_HELP_OK")


def check_export_tools():
    """核对导出接口和 ONNX 静态检查器，不对样本执行前向计算。"""
    import torch
    import torch.onnx
    import onnx
    from onnx import TensorProto, helper

    print("PYTHON", sys.version.split()[0], "TORCH", torch.__version__, "ONNX", onnx.__version__)
    # 这些版本用于评估后续导出方案。包元数据存在不能证明扩展能正常加载。
    for name in ("torchvision", "onnxscript", "onnx-ir", "numpy", "protobuf", "PyYAML"):
        try:
            print(name, metadata.version(name))
        except metadata.PackageNotFoundError:
            print(name, "未安装")
    if not callable(torch.onnx.export) or "torch_npu" in sys.modules:
        raise RuntimeError("请检查 torch.onnx.export 和 Torch 后端自动加载设置")
    # 在内存构造只有一个恒等节点的图，检查 Python 包和原生检查器能否共同工作。
    graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])], "check_base",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])])
    onnx.checker.check_model(helper.make_model(graph))
    print("ONNX_CHECK_OK")


def main():
    """独立报告两组检查结果，任一组失败都返回非零退出码。"""
    failed = False
    for check in (check_atc, check_export_tools):
        try:
            check()
        except Exception as error:
            print(f"{check.__name__} 失败 {type(error).__name__} {error}", file=sys.stderr)
            failed = True
    if failed:
        raise SystemExit(1)
    print("CONVERTER_BASE_OK")


if __name__ == "__main__":
    main()
