"""在转换容器内根据静态输入规格调用 ATC，核对 OM 文件并记录编译参数与摘要。"""

import hashlib
import json
from pathlib import Path
import subprocess


# 首版仅支持本板芯片。输出保留 FP32，便于业务侧读取原始概率和检测头分数。
SOC = "Ascend310P1"
ENTRY = "/opt/om_converter/deploy/entry.sh"


def arguments(source, prefix, inputs):
    """生成单个 ATC 参数数组，双输入合在同一个参数内，避免分号被 Shell 解释。"""
    shape = ";".join(f"{name}:" + ",".join(map(str, dims)) for name, dims in inputs.items())
    return ["atc", f"--model={source}", "--framework=5", f"--output={prefix}",
            "--input_format=NCHW", f"--input_shape={shape}", "--output_type=FP32",
            f"--soc_version={SOC}"]


def compile_graph(source: Path, info, output: Path, image_id, version):
    """通过固化入口仅向 ATC 子进程提供驱动库。失败保留日志，不写成功清单。"""
    name = source.stem
    target = output / f"{name}.om"
    manifest = output / "compile.json"
    if target.exists() or manifest.exists():
        raise FileExistsError(f"已有编译结果 {output}")
    if hashlib.sha256(source.read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError("编译输入与静态检查摘要不一致")
    args = arguments(source, output / name, info["spec"]["inputs"])
    print("ATC_START", name, *args)
    log = output / "atc.log"
    with log.open("xb") as stream:
        result = subprocess.run(["/bin/bash", ENTRY, *args], cwd=output,
                                stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode or not target.is_file() or target.stat().st_size == 0:
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 8192))
            print(stream.read().decode(errors="replace"))
        raise RuntimeError(f"ATC 返回 {result.returncode}，请核对 {target.name} 和 atc.log")
    record = {"version": version, "image": image_id, "soc": SOC, "model": name, "arguments": args,
              "onnx": info, "file": target.name, "bytes": target.stat().st_size,
              "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
    with manifest.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return record
