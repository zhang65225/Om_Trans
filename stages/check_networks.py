"""5.2 在转换容器构造双模型并严格加载，只比对结构与权重，不推理。"""

import json
from pathlib import Path
import sys

import torch

from core.networks import load_network


def main():
    """任一模型失败时返回非零，不打印整体成功标志。"""
    config = Path(__file__).resolve().parents[1] / "config/weights.json"
    specs = json.loads(config.read_text(encoding="utf-8"))
    print("TORCH", torch.__version__)
    for name in ("tinycd", "yolo"):
        spec = specs[name]
        try:
            network, report = load_network(name, Path("/weights") / spec["file"], spec)
        except Exception as exc:
            print("NETWORK_FAILED", name, type(exc).__name__, str(exc)[:1200], file=sys.stderr)
            return 1
        print("NETWORK_OK", name, json.dumps(report, ensure_ascii=False))
        del network
    print("NETWORKS_OK models=2 strict=1 forward=0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
