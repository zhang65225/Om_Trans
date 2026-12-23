"""在宿主模拟 Docker，检查 ONNX 和 ATC 分步命令的挂载、输出隔离和失败处理。"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class StageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name)
        self.project = base / "test project"
        for folder in ("stages", "config", "core", "models", "deploy"):
            shutil.copytree(ROOT / folder, self.project / folder)
        self.image = json.loads((ROOT / "evidence/converter_8.5.1-rc1.json").read_text())["image"]
        for spec in json.loads((ROOT / "config/weights.json").read_text()).values():
            weight = base / "Assets/models" / spec["file"]
            weight.parent.mkdir(parents=True)
            weight.touch()
        docker = base / "docker"
        docker.write_text("""#!/usr/bin/env bash
case "$3" in
    image) echo "$IMAGE" ;;
    run) printf '%s\\n' "$@" > args; exit 42 ;;
    *) exit 99 ;;
esac
""")
        docker.chmod(0o755)
        self.env = dict(PATH=f"{base}:{os.environ['PATH']}", IMAGE=self.image)

    def invoke(self, code, *args, stage='onnx'):
        """确认管道没有覆盖容器返回码。"""
        result = subprocess.run(["bash", f"stages/{stage}.sh", *args], cwd=self.project,
                                env=self.env, capture_output=True)
        self.assertEqual(result.returncode, code, result.stderr)
        if code == 42:
            params = (self.project / "args").read_text().splitlines()
            self.assertIn("--read-only", params)
            self.assertIn("--pull=never", params)
            self.assertEqual(params[params.index("--network") + 1], "none")
            self.assertFalse({"--device", "--privileged", "--entrypoint"} & set(params))
            return [v for v in params if v.startswith("type=bind,")]

    def test_modes(self):
        mounts = self.invoke(42, "selftest")
        self.assertTrue(all(m.endswith(",readonly") for m in mounts))
        self.assertNotIn("/weights/", str(mounts))
        for name in ("tinycd", "yolo"):
            self.invoke(1, "check", name, "v1")
            mounts = self.invoke(42, "export", name, "v1")
            self.assertEqual(sum("dst=/weights/" in m for m in mounts), 1)
            self.assertIn(f"dst=/weights/{name}/", str(mounts))
            writable = [m for m in mounts if not m.endswith(",readonly")]
            self.assertEqual(len(writable), 1)
            self.assertTrue(writable[0].endswith("dst=/artifact"))
            folder = self.project / "outputs/onnx/v1" / name
            self.invoke(1, "export", name, "v1")
            (folder / f"{name}.onnx").touch()
            (folder / "export.json").touch()
            mounts = self.invoke(42, "check", name, "v1")
            self.assertTrue(all(m.endswith(",readonly") for m in mounts))
            self.assertNotIn("/weights/", str(mounts))
            self.assertNotIn("/models/", str(mounts))

    def test_atc_modes(self):
        """在临时脚本副本中换用模拟驱动目录，宿主无须安装 Ascend。"""
        script = self.project / "stages/atc.sh"
        driver = self.project / "driver"
        driver.mkdir()
        (driver / "libascend_hal.so").touch()
        script.write_text(script.read_text().replace("driver=/usr/local/Ascend/driver/lib64",
                                                     'driver="$project/driver"'))
        self.invoke(2, "smoke", "extra", stage="atc")
        self.invoke(1, "tinycd", "v1", stage="atc")
        mounts = self.invoke(42, "smoke", stage="atc")
        self.assertFalse(any("/weights/" in m or "/artifact" in m for m in mounts))
        self.assertEqual(sum(not m.endswith(",readonly") for m in mounts), 1)
        folder = self.project / "outputs/onnx/v1/tinycd"
        folder.mkdir(parents=True)
        (folder / "tinycd.onnx").touch()
        (folder / "export.json").touch()
        mounts = self.invoke(42, "tinycd", "v1", stage="atc")
        self.assertTrue(any(m.endswith("dst=/artifact,readonly") for m in mounts))
        self.assertEqual(sum(not m.endswith(",readonly") for m in mounts), 1)
        self.invoke(1, "tinycd", "v1", stage="atc")

    def test_invalid(self):
        for args in [(), ("check",), ("export", "tinycd", "../escape"),
                     ("export", "unknown", "v1"), ("selftest", "extra")]:
            self.invoke(2, *args)
        self.env["IMAGE"] = "wrong"
        self.invoke(1, "export", "tinycd", "v1")
        self.assertFalse((self.project / "outputs").exists())
