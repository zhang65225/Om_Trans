"""供宿主和转换容器读写清单、核对文件摘要和有序模型接口，仅依赖标准库。"""

import hashlib
import json


MODELS = ("tinycd", "yolo")


def read_json(path):
    """读取普通文件中的配置或清单，拒绝链接。"""
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"缺少清单或清单是链接 {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, record):
    """独占创建清单，保留输入输出的声明顺序。"""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def stream_digest(stream):
    """分块读取至文件末尾，调用方可以继续使用同一文件句柄。"""
    result = hashlib.sha256()
    for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
        result.update(chunk)
    return result.hexdigest()


def digest(path):
    """计算指定文件的 SHA256，适用于镜像归档和模型文件。"""
    with path.open("rb") as stream:
        return stream_digest(stream)


def file_info(path):
    """只接受非空的普通产物文件。"""
    if path.is_symlink() or not path.is_file() or not path.stat().st_size:
        raise ValueError(f"文件缺失、为空或是链接 {path}")
    return {"sha256": digest(path), "bytes": path.stat().st_size}


def check_file(path, record):
    """对照清单复核磁盘上的文件。"""
    if any(record[key] != value for key, value in file_info(path).items()):
        raise ValueError(f"大小或 SHA256 不符 {path}")


def check_spec(name, saved, spec):
    """字典相等不代表端口顺序一致，双时相输入和多尺度输出须按位置比较。"""
    if saved != spec or any(list(saved[key]) != list(spec[key]) for key in ("inputs", "outputs")):
        raise ValueError(f"{name} 输入输出接口或顺序不符")


def check_export(name, version, image, record, spec, weight_sha):
    """静态检查、编译及发布共用同一套导出来源检查。"""
    if (record["model"] != name or record["version"] != version or record["image"] != image
            or record["file"] != f"{name}.onnx" or record["weights"]["sha256"] != weight_sha):
        raise ValueError(f"{name} 模型、版本、镜像或权重与导出记录不符")
    check_spec(name, record["spec"], spec)
