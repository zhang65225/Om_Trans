"""离线验证 5.1 静态检查及宿主调度，不访问真实 Docker 和设备。"""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import zipfile

from core.weights import inspect_weight


ROOT = Path(__file__).resolve().parents[1]


class WeightTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.path = self.folder / "test.pt"
        # 使用虚构模块。若误用 pickle.load，会在导入时失败。
        with zipfile.ZipFile(self.path, "w") as archive:
            archive.writestr("test/data.pkl", b"\x80\x02X\x05\x00\x00\x00modelcmissing_module\nOBB26\n.")
            archive.writestr("test/data/0", b"abcd")
        self.spec = {"file": "test.pt", "sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
                     "keys": ["model"], "globals": ["missing_module OBB26"]}

    def test_static_only(self):
        result = inspect_weight(self.folder, self.spec)
        self.assertEqual(result["storage_blocks"], 1)
        self.assertEqual(result["bytes"], self.path.stat().st_size)

    def test_reject_hash_before_reading_zip(self):
        self.path.write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            inspect_weight(self.folder, self.spec)

    def test_reject_wrong_model(self):
        for field in ("keys", "globals"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                inspect_weight(self.folder, dict(self.spec, **{field: ["wrong"]}))

    def test_host(self):
        """模拟板端，验证镜像、挂载、禁网、日志以及 tee 后的失败码。"""
        for item in ("stages/check_weights.sh", "stages/check_weights.py", "core/weights.py",
                     "config/weights.json", "deploy/converter_image.sh"):
            dest = self.folder / item
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(ROOT / item, dest)
        image = json.loads((ROOT / "evidence/converter_8.5.1-rc1.json").read_text())["image"]
        docker = self.folder / "docker"
        docker.write_text("""#!/bin/bash
case "$3" in
    image) echo "$IMAGE" ;;
    run) printf '%s\\n' "$@" > args; echo "failed" >&2; exit 42 ;;
    *) exit 93 ;;
esac
""")
        docker.chmod(0o755)
        env = dict(PATH=f"{self.folder}:{os.environ['PATH']}", IMAGE=image)
        cmd = ["bash", "stages/check_weights.sh"]
        result = subprocess.run(cmd, cwd=self.folder, env=env, capture_output=True)
        self.assertEqual(result.returncode, 42, result.stderr)
        args = (self.folder / "args").read_text().splitlines()
        self.assertEqual(args[-5:], [image, "python3", "-S", "-m", "stages.check_weights"])
        self.assertEqual(args[args.index("--network") + 1], "none")
        self.assertNotIn("--device", args)
        self.assertNotIn("--privileged", args)
        mounts = [arg for arg in args if arg.startswith("type=bind,")]
        self.assertEqual(len(mounts), 5)
        self.assertTrue(all(arg.endswith(",readonly") for arg in mounts))
        self.assertEqual(sum("dst=/weights/" in arg for arg in mounts), 2)
        log, = (self.folder / "logs").glob("*.log")
        self.assertIn("failed", log.read_text())
        # 5.2 继续使用同一镜像和两份权重，额外挂载本地模型实现，允许导入镜像里的 Torch。
        result = subprocess.run(cmd + ["--networks"], cwd=self.folder, env=env, capture_output=True)
        self.assertEqual(result.returncode, 42, result.stderr)
        args = (self.folder / "args").read_text().splitlines()
        self.assertEqual(args[-4:], [image, "python3", "-m", "stages.check_networks"])
        self.assertEqual(args[args.index("--network") + 1], "none")
        self.assertFalse({"--device", "--privileged", "--entrypoint"} & set(args))
        mounts = [arg for arg in args if arg.startswith("type=bind,")]
        self.assertEqual(len(mounts), 9)
        for mount in mounts:
            self.assertTrue(mount.endswith(",readonly"))
            if "dst=/opt/om_converter/" in mount:
                item = mount.split("dst=/opt/om_converter/")[1].split(",")[0]
                self.assertTrue((ROOT / item).is_file(), item)
        self.assertEqual(sum("dst=/weights/" in arg for arg in mounts), 2)
        self.assertEqual(len(list((self.folder / "logs").glob("check_networks_*.log"))), 1)
        bad = subprocess.run(cmd + ["--bad"], cwd=self.folder, env=env, capture_output=True)
        self.assertEqual(bad.returncode, 2)
        # 恶意路径不得进入 Docker 参数。
        config = self.folder / "config/weights.json"
        specs = json.loads(config.read_text())
        specs["yolo"]["file"] = "yolo/../wrong.pt"
        config.write_text(json.dumps(specs))
        result = subprocess.run(cmd, cwd=self.folder, env=env, capture_output=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("非法权重路径", result.stderr.decode())
