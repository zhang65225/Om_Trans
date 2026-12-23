"""在转换容器内导出指定模型的 ONNX 文件或独立检查已有文件，并输出结果摘要。"""

import argparse
import json
from pathlib import Path
import sys

from core.artifacts import MODELS
from core.onnx_graph import check_model, export_model


def main():
    """只执行所选阶段，失败返回非零，宿主保留日志。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "check"))
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("image_id")
    parser.add_argument("version")
    args = parser.parse_args()
    config = Path(__file__).resolve().parents[1] / "config"
    try:
        if args.action == "export":
            record = export_model(args.model, Path("/artifact"), config, Path("/weights"), args.image_id, args.version)
        else:
            record = check_model(args.model, Path("/artifact"), config, args.image_id, args.version)
    except Exception as exc:
        print("ONNX_FAILED", args.action, args.model, type(exc).__name__, exc, file=sys.stderr)
        return 1
    print(f"ONNX_{args.action.upper()}_OK", args.model, json.dumps(record, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
