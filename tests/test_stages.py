"""在宿主模拟 Docker，检查镜像、权重、ONNX 和 ATC 入口的挂载、输出隔离和失败处理。"""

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
        for folder in ("stages", "config", "core", "models", "deploy", "tests"):
            shutil.copytree(ROOT / folder, self.project / folder)
        self.image = json.loads((ROOT / "evidence/converter_8.5.1-rc1.json").read_text())["image"]
        for spec in json.loads((ROOT / "config/weights.json").read_text()).values():
            weight = base / "Assets/models" / spec["file"]
            weight.parent.mkdir(parents=True)
            weight.touch()
        docker = base / "docker"
        docker.write_text("""#!/usr/bin/env bash
set -eu
[[ $1 == --host && $2 == unix:///var/run/docker.sock ]]
case "$3" in
    image) echo "$IMAGE" ;;
    run) printf '%s\\n' "$@" > args; echo failed >&2; exit 42 ;;
    *) exit 99 ;;
esac
""")
        docker.chmod(0o755)
        self.env = dict(PATH=f"{base}:{os.environ['PATH']}", IMAGE=self.image)

    def invoke(self, code, *args, stage='onnx'):
        """确认管道没有覆盖容器返回码。"""
        script = "deploy/check_image.sh" if stage == "check_image" else f"stages/{stage}.sh"
        result = subprocess.run(["bash", script, *args], cwd=self.project,
                                env=self.env, capture_output=True)
        self.assertEqual(result.returncode, code, result.stderr)
        if code == 42:
            params = (self.project / "args").read_text().splitlines()
            self.params = params
            self.assertIn("--rm", params)
            self.assertIn("--read-only", params)
            self.assertIn("--pull=never", params)
            self.assertEqual(params[params.index("--network") + 1], "none")
            self.assertFalse({"--device", "--privileged", "--entrypoint", "-v", "--volume"} & set(params[:params.index(self.image)]))
            mounts = [v for v in params if v.startswith("type=bind,")]
            for mount in mounts:
                if "dst=/opt/om_converter/" in mount:
                    item = mount.split("dst=/opt/om_converter/")[1].split(",")[0]
                    self.assertTrue((self.project / item).is_file(), item)
                    self.assertTrue(mount.endswith(",readonly"))
            return mounts

    def test_check_image(self):
        self.env["IMAGE"] = "wrong"
        self.invoke(1, stage="check_image")
        self.assertFalse((self.project / "args").exists())
        self.env["IMAGE"] = self.image
        mounts = self.invoke(42, stage="check_image")
        driver = "/usr/local/Ascend/driver/lib64"
        self.assertEqual(mounts, [f"type=bind,src={driver},dst={driver},readonly"])
        self.assertEqual(self.params[-1], self.image)

    def test_weight_modes(self):
        for args, mode in [((), "check_weights"), (("--networks",), "check_networks")]:
            mounts = self.invoke(42, *args, stage="check_weights")
            command = [self.image, "python3"] + ([] if args else ["-S"]) + ["-m", f"stages.{mode}"]
            self.assertEqual(self.params[-len(command):], command)
            self.assertTrue(all(m.endswith(",readonly") for m in mounts))
            self.assertEqual(sum("dst=/weights/" in m for m in mounts), 2)
            self.assertEqual(any("/models/tinycd/network.py" in m for m in mounts), bool(args))
            log, = (self.project / "logs").glob(f"{mode}_*.log")
            self.assertIn("failed", log.read_text())
        self.invoke(2, "--bad", stage="check_weights")

    def test_weight_paths(self):
        config = self.project / "config/weights.json"
        specs = json.loads(config.read_text())
        for invalid in ("yolo/../wrong.pt", "yolo/v1/bad,ro", "yolo/v1/missing.pt"):
            specs["yolo"]["file"] = invalid
            config.write_text(json.dumps(specs))
            self.invoke(1, stage="check_weights")
            self.invoke(1, "export", "yolo", "v1")
        self.assertFalse((self.project / "args").exists())
        self.assertFalse((self.project / "outputs").exists())

    def test_modes(self):
        mounts = self.invoke(42, "selftest")
        self.assertTrue(all(m.endswith(",readonly") for m in mounts))
        self.assertNotIn("/weights/", str(mounts))
        for name in ("tinycd", "yolo"):
            self.invoke(1, "check", name, "v1")
            mounts = self.invoke(42, "export", name, "v1")
            self.assertEqual(sum("dst=/weights/" in m for m in mounts), 1)
            self.assertIn(f"dst=/weights/{name}/", str(mounts))
            networks = {m.split("dst=/opt/om_converter/models/")[1].split("/")[0]
                        for m in mounts if "dst=/opt/om_converter/models/" in m}
            self.assertEqual(networks, {name})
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
        self.assertFalse(any("/weights/" in m or "dst=/artifact," in m for m in mounts))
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
