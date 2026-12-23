"""在宿主核对两套转换产物并发布带摘要的双 OM 版本，保留原始权重和已有版本。"""

import os
from pathlib import Path
import re
import shutil
import tempfile

from core.artifacts import MODELS, check_export, check_file, check_spec, read_json, write_json
from core.atc import SOC, arguments


def validate_version(version):
    """限制为与导出、编译入口一致的单个目录名。"""
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,62}", version):
        raise ValueError("版本号不合法")


def om_path(name, version):
    """独立的 om_ 前缀避免与原始权重摘要目录混用。"""
    return Path(name) / f"om_{version}" / f"{name}.om"


def check_records(name, version, image, export, compile_info, spec, weight_sha):
    """交叉核对导出和编译记录，确保输入顺序、编译目标及模型来源一致。"""
    graph = compile_info["onnx"]
    check_export(name, version, image, export, spec, weight_sha)
    if (graph["model"] != name or compile_info["model"] != name
            or compile_info["file"] != f"{name}.om" or compile_info["version"] != version):
        raise ValueError(f"{name} 编译模型或版本不符")
    if compile_info["image"] != image or compile_info["soc"] != SOC:
        raise ValueError(f"{name} 编译镜像或芯片不符")
    check_spec(name, graph["spec"], spec)
    if graph["sha256"] != export["sha256"] or graph["bytes"] != export["bytes"]:
        raise ValueError(f"{name} 编译输入与导出文件不符")
    expected = arguments(f"/artifact/{name}.onnx", f"/output/{name}", spec["inputs"])
    if compile_info["arguments"] != expected:
        raise ValueError(f"{name} ATC 参数不符")


def prepare(project, version):
    """先完整验证两个模型，任何一项不合格时均不向 Assets 写入。"""
    validate_version(version)
    image = read_json(project / "evidence/converter_8.5.1-rc1.json")["image"]
    specs = read_json(project / "config/onnx.json")
    weights = read_json(project / "config/weights.json")
    records = {}
    for name in MODELS:
        onnx_dir = project / "outputs/onnx" / version / name
        om_dir = project / "outputs/om" / version / name
        export = read_json(onnx_dir / "export.json")
        compiled = read_json(om_dir / "compile.json")
        check_records(name, version, image, export, compiled, specs[name], weights[name]["sha256"])
        check_file(onnx_dir / export["file"], export)
        check_file(om_dir / compiled["file"], compiled)
        records[name] = {"path": str(om_path(name, version)), "export": export, "compile": compiled}
    return {"version": version, "soc": SOC, "image": image, "models": records}


def verify(assets, version):
    """独立复核已发布的版本，只读共享目录，不依赖当前配置、原始权重或中间文件。"""
    validate_version(version)
    index = assets / "om_releases" / f"{version}.json"
    if index.resolve() != assets.resolve() / index.relative_to(assets):
        raise ValueError(f"发布清单路径含链接 {index}")
    manifest = read_json(index)
    if (manifest["version"] != version or manifest["soc"] != SOC
            or set(manifest["models"]) != set(MODELS)):
        raise ValueError("发布清单的版本、芯片或模型集合不符")
    for name in MODELS:
        record = manifest["models"][name]
        path = om_path(name, version)
        if record["path"] != str(path) or (assets / path).resolve() != assets.resolve() / path:
            raise ValueError(f"{name} 发布路径不符")
        export, compiled = record["export"], record["compile"]
        check_records(name, version, manifest["image"], export, compiled,
                      export["spec"], export["weights"]["sha256"])
        check_file(assets / path, compiled)
    return manifest


def publish(project, assets, version):
    """在共享目录临时复制并复核，最后以不覆盖的硬链接发布清单作为双模型就绪标志。"""
    manifest = prepare(project, version)
    index = assets / "om_releases" / f"{version}.json"
    if index.exists() or index.is_symlink():
        raise FileExistsError(f"发布版本已存在 {index}")
    # 只在目标所在的文件系统暂存。禁止通过父目录链接写入其他位置。
    destinations = [assets / om_path(name, version) for name in MODELS]
    for path in [*destinations, index]:
        if path.resolve() != assets.resolve() / path.relative_to(assets):
            raise ValueError(f"发布路径含链接 {path}")
    with tempfile.TemporaryDirectory(prefix=".om_stage_", dir=assets) as tmp:
        staging = Path(tmp)
        for name, dest in zip(MODELS, destinations):
            source = project / "outputs/om" / version / name / dest.name
            shutil.copyfile(source, staging / dest.name)
            check_file(staging / dest.name, manifest["models"][name]["compile"])
        for name, dest in zip(MODELS, destinations):
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(staging / dest.name, dest)
            except FileExistsError:
                # 上次中断留下的文件只有摘要完全相同时才允许复用，冲突时保留现场。
                check_file(dest, manifest["models"][name]["compile"])
        index.parent.mkdir(exist_ok=True)
        pending = staging / "manifest.json"
        write_json(pending, manifest)
        os.link(pending, index)
    return verify(assets, version)
