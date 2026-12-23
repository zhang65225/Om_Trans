"""静态核对指定版本的 PyTorch 权重，不导入训练框架或反序列化对象。"""

import hashlib
from pathlib import Path
import pickletools
import zipfile


def inspect_weight(root: Path, spec: dict) -> dict:
    """先核对完整文件摘要，再读取 ZIP 目录和 pickle 指令中的版本特征。

    Args:
        root: 权重只读挂载根目录。
        spec: 受版本控制的相对路径、文件摘要和预期标记。

    Returns:
        可写入检查记录的版本和存储信息。存储块数不等于网络层数。
    """
    path = (root / spec["file"]).resolve(strict=True)
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"权重必须是挂载目录内的普通文件 {path}")

    # 两步共用同一个打开的文件。陌生版本在解析归档之前就会被拒绝。
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        size = stream.tell()
        if digest.hexdigest() != spec["sha256"]:
            raise ValueError(f"{path.name} SHA256 不符，实际为 {digest.hexdigest()}")

        with zipfile.ZipFile(stream) as archive:
            names = archive.namelist()
            metadata = [name for name in names if name.endswith("/data.pkl")]
            if len(metadata) != 1:
                raise ValueError(f"{path.name} 需要唯一的 data.pkl")
            prefix = metadata[0][:-len("data.pkl")] + "data/"
            count = sum(name.startswith(prefix) and name[len(prefix):].isdigit() for name in names)
            if not count:
                raise ValueError(f"{path.name} 缺少张量存储块")

            # 只取两份已知权重所用协议的字面量，不调用 pickle.load 或 torch.load。
            keys, refs = set(), set()
            for op, arg, _ in pickletools.genops(archive.read(metadata[0])):
                if op.name in ("BINUNICODE", "SHORT_BINUNICODE"):
                    keys.add(arg)
                elif op.name == "GLOBAL":
                    refs.add(arg)
            for field, observed in (("keys", keys), ("globals", refs)):
                missing = set(spec[field]) - observed
                if missing:
                    raise ValueError(f"{path.name} 缺少 {field} 标记 {sorted(missing)}")

    return {"file": spec["file"], "sha256": digest.hexdigest(), "bytes": size,
            "storage_blocks": count, "keys": spec["keys"], "globals": spec["globals"]}
