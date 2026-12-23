"""在板端宿主检查、发布或复核指定版本的双 OM 文件，打印版本与两份 OM 摘要。"""

import argparse
from pathlib import Path
import sys

from core.release import prepare, publish, verify


def main():
    """由宿主标准库完成文件核验，不导入 Torch、ONNX 或启动服务。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "publish", "verify"))
    parser.add_argument("version")
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    assets = project.parent / "Assets/models"
    try:
        if args.action == "check":
            manifest = prepare(project, args.version)
        elif args.action == "publish":
            manifest = publish(project, assets, args.version)
        else:
            manifest = verify(assets, args.version)
        for name, record in manifest["models"].items():
            compiled = record["compile"]
            print("OM_OK", name, f"bytes={compiled['bytes']}", f"sha256={compiled['sha256']}")
        if args.action != "check":
            print("MANIFEST", assets / "om_releases" / f"{args.version}.json")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print("RELEASE_FAILED", args.action, args.version, exc, file=sys.stderr)
        return 1
    print(f"RELEASE_{args.action.upper()}_OK", args.version)
    return 0


if __name__ == "__main__":
    sys.exit(main())
