"""在板端宿主离线构建、核验转换环境归档。只依赖 Python 标准库，不操作 Docker。"""

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import tarfile
import tempfile
import zipfile

from deploy.check_export_deps import WHEEL_SHA256


ROOT = Path(__file__).resolve().parents[1]
OFFLINE = ROOT.parent / "Assets/offline/mindie_3_0_0"
RELEASES = ROOT / "releases"
# 对应已实测的 14 层 ARM64 归档。整体文件摘要、配置 ID 和最终镜像 ID 分别校验。
BASE_NAME = "mindie3.0.0-arm64.docker.tar"
BASE_SHA = "79425efe3679c89b06af757977e6c476e16f844b9cb7eb437e407a1226edff5e"
BASE_ID = "0e7a79ee79783f60c1ec661a47ecd96234b4c62c3a264a3a8f357cb15e865992"
WHEEL = "wheels/torchvision-0.24.0-cp311-cp311-manylinux_2_28_aarch64.whl"
WORKDIR = "/opt/om_converter"
FILES = ("entry.sh", "check_base.py", "check_export_deps.py")
EXTRA = "14/layer.tar"
# 基础归档超过 6 GiB，只将小型转换层放入内存。
BLOCK = 4 * 1024 * 1024


def digest(path):
    """分块校验磁盘文件，不解包基础层。"""
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(BLOCK), b""):
            result.update(chunk)
    return result.hexdigest()


def add(archive, name, data, mode=0o644):
    """写入固定权限、属主和时间的普通文件，保证同一版本可复建。"""
    item = tarfile.TarInfo(name)
    item.size = len(data)
    item.mode = mode
    archive.addfile(item, io.BytesIO(data))


def converter_layer(offline):
    """只添加三个容器脚本和已核验的 TorchVision，不遍历工程、模型或输出目录。"""
    wheel = (offline / WHEEL).read_bytes()
    if hashlib.sha256(wheel).hexdigest() != WHEEL_SHA256:
        raise ValueError("TorchVision 离线包摘要错误")
    output = io.BytesIO()
    prefix = WORKDIR.lstrip("/")
    seen = set()
    with tarfile.open(fileobj=output, mode="w") as layer:
        for name in FILES:
            source = ROOT / "deploy" / name
            if source.is_symlink() or not source.is_file():
                raise ValueError(f"检查部署文件 {source}")
            add(layer, f"{prefix}/deploy/{name}", source.read_bytes(), 0o755 if name == "entry.sh" else 0o644)
        with zipfile.ZipFile(io.BytesIO(wheel)) as package:
            for item in package.infolist():
                if item.is_dir():
                    continue
                name = item.filename
                if (name in seen or name.startswith("/") or ".." in Path(name).parts
                        or ".data/" in name or name.endswith(".pth") or str(Path(name)) != name):
                    raise ValueError(f"不支持的 wheel 文件路径 {name}")
                seen.add(name)
                add(layer, f"{prefix}/vendor/{name}", package.read(item))
    return output.getvalue()


def image_spec(base, layer, version):
    """校验基础配置，生成保留原有 CANN 路径的独立入口和 Docker 清单。"""
    manifest, = json.load(base.extractfile("manifest.json"))
    raw = base.extractfile(manifest["Config"]).read()
    config = json.loads(raw)
    layers = manifest["Layers"]
    if (hashlib.sha256(raw).hexdigest() != BASE_ID or config["os"] != "linux"
            or config["architecture"] != "arm64" or len(config["rootfs"]["diff_ids"]) != 14
            or layers != [f"{i:02d}/layer.tar.gz" for i in range(14)]):
        raise ValueError("基础镜像配置、平台或层序错误")
    tag = "om-converter:" + version
    config["rootfs"]["diff_ids"].append("sha256:" + hashlib.sha256(layer).hexdigest())
    config["history"].append({"created_by": tag})
    settings = config["config"]
    settings.update(WorkingDir=WORKDIR, Entrypoint=["/bin/bash", WORKDIR + "/deploy/entry.sh"],
                    Cmd=["check"], Labels={"om_converter.version": version})
    # 只覆盖转换环境私有的三个变量。容器内优先加载固化依赖，不自动注册 NPU 后端。
    env = dict(value.split("=", 1) for value in settings["Env"])
    env.update(TORCH_DEVICE_BACKEND_AUTOLOAD="0", PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=WORKDIR + "/vendor:" + env["PYTHONPATH"])
    settings["Env"] = [f"{key}={value}" for key, value in env.items()]
    data = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    key = hashlib.sha256(data).hexdigest()
    return {"Config": key + ".json", "RepoTags": [tag], "Layers": layers + [EXTRA]}, data


def write_archive(base, path, manifest, config, layer):
    """按基础镜像原顺序复制压缩层，末层使用未压缩的 tar。"""
    with tarfile.open(path, "x", copybufsize=BLOCK) as output:
        add(output, manifest["Config"], config)
        for name in manifest["Layers"][:-1]:
            with base.extractfile(name) as source:
                output.addfile(base.getmember(name), source)
        add(output, EXTRA, layer)
        add(output, "manifest.json", json.dumps([manifest]).encode())


def verify_archive(base, path, manifest, config, layer):
    """逐层对照原包，末层与当前源码和 wheel 重建出的字节完全一致才通过。"""
    with tarfile.open(path) as archive:
        if archive.getnames() != [manifest["Config"], *manifest["Layers"], "manifest.json"]:
            raise ValueError("归档存在多余、缺失或乱序的文件")
        for member in archive:
            if not member.isfile():
                raise ValueError(f"归档中包含非常规文件 {member.name}")
        if (json.load(archive.extractfile("manifest.json")) != [manifest]
                or archive.extractfile(manifest["Config"]).read() != config
                or archive.extractfile(EXTRA).read() != layer):
            raise ValueError("清单、镜像配置或转换层与构建输入不符")
        for name in manifest["Layers"][:-1]:
            with base.extractfile(name) as src, archive.extractfile(name) as dst:
                if base.getmember(name).size != archive.getmember(name).size:
                    raise ValueError(f"基础层大小错误 {name}")
                for chunk in iter(lambda: src.read(BLOCK), b""):
                    if dst.read(len(chunk)) != chunk:
                        raise ValueError(f"基础层内容错误 {name}")
    return {"tag": manifest["RepoTags"][0], "image": "sha256:" + hashlib.sha256(config).hexdigest(),
            "base": "sha256:" + BASE_ID, "base_archive_sha256": BASE_SHA,
            "layer": "sha256:" + hashlib.sha256(layer).hexdigest(), "layer_bytes": len(layer),
            "wheel_sha256": WHEEL_SHA256, "archive_bytes": path.stat().st_size, "sha256": digest(path)}


def release(action, version, offline=OFFLINE, releases=RELEASES):
    """构建时先复核再发布，单独验证时只读已有文件，禁止覆盖已发布版本。"""
    if action not in ("build", "verify") or not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,62}", version):
        raise ValueError("操作或版本号无效")
    target = releases / version
    if target.is_symlink() or (action == "build" and target.exists()):
        raise FileExistsError(target)
    source = offline / BASE_NAME
    if digest(source) != BASE_SHA:
        raise ValueError("基础归档摘要不符")
    layer = converter_layer(offline)
    with tarfile.open(source) as base:
        manifest, config = image_spec(base, layer, version)
        if action == "verify":
            record = verify_archive(base, target / "converter.tar", manifest, config, layer)
            if json.loads((target / "image.json").read_text()) != record:
                raise ValueError("发布记录与实测摘要不符")
            return record
        releases.mkdir(parents=True, exist_ok=True)
        # 基础层整份保留，额外预留 256 MiB 给归档头、清单和文件系统开销。
        if shutil.disk_usage(releases).free < source.stat().st_size + len(layer) + 256 * 2**20:
            raise OSError("归档盘可用空间不足")
        with tempfile.TemporaryDirectory(dir=releases) as staging:
            folder = Path(staging) / "package"
            folder.mkdir()
            path = folder / "converter.tar"
            write_archive(base, path, manifest, config, layer)
            print("CONVERTER_ARCHIVE_WRITTEN", flush=True)
            record = verify_archive(base, path, manifest, config, layer)
            (folder / "image.json").write_text(json.dumps(record, indent=2) + "\n")
            if target.exists() or target.is_symlink():
                raise FileExistsError(target)
            folder.rename(target)
            return record


def main():
    """从宿主工程根目录执行，支持为离线介质指定输入和输出父目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "verify"))
    parser.add_argument("version")
    parser.add_argument("--offline", type=Path, default=OFFLINE)
    parser.add_argument("--dest", type=Path, default=RELEASES)
    args = parser.parse_args()
    result = release(args.action, args.version, args.offline, args.dest)
    print("CONVERTER_ARCHIVE_OK", json.dumps(result))


if __name__ == "__main__":
    main()
