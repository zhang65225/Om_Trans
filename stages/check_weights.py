"""在转换容器内核对 TinyCD 和 YOLO 原始权重的文件摘要和结构标记。

第 5.1 步默认逐项打印检查结果。宿主脚本使用 --list-files 时只列出待挂载的相对路径。
"""

import argparse
import json
from pathlib import Path
import sys
import zipfile

from core.weights import inspect_weight


def main():
    """逐项打印检查结果，任一失败均退出非零，只有两份都通过才给出总标志。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/weights"), help="原始权重根目录")
    parser.add_argument("--list-files", action="store_true", help="宿主只输出两份权重的相对路径供挂载")
    parser.add_argument("--model", choices=("tinycd", "yolo"), help="仅配合 --list-files 为导出选择单份原件")
    args = parser.parse_args()
    if args.model and not args.list_files:
        parser.error("--model 必须配合 --list-files 使用")
    config = Path(__file__).resolve().parents[1] / "config" / "weights.json"
    try:
        specs = json.loads(config.read_text(encoding="utf-8"))
        models = (args.model,) if args.model else ("tinycd", "yolo")
        if args.list_files:
            for model in models:
                name = specs[model]["file"]
                path = Path(name)
                # 约束挂载源和目标，禁止越界路径、空版本及 Docker 挂载参数分隔符。
                if (len(path.parts) != 3 or path.parts[0] != model or ".." in path.parts
                        or str(path) != name or not name.isprintable() or "," in name):
                    raise ValueError(f"非法权重路径 {name!r}")
                print(name)
            return 0
        for model in models:
            result = inspect_weight(args.root, specs[model])
            print("WEIGHT_OK", model, json.dumps(result, ensure_ascii=False))
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        print(f"WEIGHTS_FAILED {exc}", file=sys.stderr)
        return 1
    print("WEIGHTS_OK models=2")
    return 0


if __name__ == "__main__":
    sys.exit(main())
