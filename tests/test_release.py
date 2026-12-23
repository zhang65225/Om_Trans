"""用宿主临时目录模拟双模型交付，检查版本冲突、文件损坏和中断后复核。"""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from core.atc import SOC, arguments
from core.release import MODELS, om_path, prepare, publish, verify


ROOT = Path(__file__).resolve().parents[1]


def save(path, data):
    """为每个测试独立构造文件和记录，不操作板端原件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {"file": path.name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.project = Path(self.temp.name) / "Om_Converter"
        self.assets = self.project.parent / "Assets/models"
        self.assets.mkdir(parents=True)
        for item in ("config", "evidence", "core", "stages"):
            shutil.copytree(ROOT / item, self.project / item)
        specs = json.loads((ROOT / "config/onnx.json").read_text())
        weights = json.loads((ROOT / "config/weights.json").read_text())
        image = json.loads((ROOT / "evidence/converter_8.5.1-rc1.json").read_text())["image"]
        for name in MODELS:
            spec = specs[name]
            base = {"version": "v1", "image": image, "model": name}
            graph_dir = self.project / "outputs/onnx/v1" / name
            om_dir = self.project / "outputs/om/v1" / name
            graph = save(graph_dir / f"{name}.onnx", f"test graph {name}".encode())
            om = save(om_dir / f"{name}.om", f"fixture {name}".encode())
            export = dict(base, **graph, spec=spec, weights=weights[name])
            (graph_dir / "export.json").write_text(json.dumps(export))
            args = arguments(f"/artifact/{name}.onnx", f"/output/{name}", spec["inputs"])
            compiled = dict(base, **om, onnx=dict(graph, model=name, spec=spec), arguments=args, soc=SOC)
            (om_dir / "compile.json").write_text(json.dumps(compiled))

    def test_host(self):
        """从分步入口验证只读检查、正式发布、脱离中间产物复核以及拒绝覆盖。"""
        def run(action, code=0, version="v1"):
            result = subprocess.run(["bash", "stages/release.sh", action, version],
                                    cwd=self.project, capture_output=True, text=True)
            self.assertEqual(result.returncode, code, result.stdout + result.stderr)
            if code == 0:
                self.assertIn(f"RELEASE_{action.upper()}_OK", result.stdout)

        run("publish", 2, "../other")
        run("check")
        self.assertEqual(list(self.assets.iterdir()), [])
        run("publish")
        run("publish", 1)
        (self.project / "outputs").rename(self.project / "saved")
        run("verify")
        (self.assets / om_path("tinycd", "v1")).write_bytes(b"changed")
        run("verify", 1)

    def test_incomplete_or_wrong_model(self):
        path = self.project / "outputs/om/v1/yolo/compile.json"
        original = json.loads(path.read_text())
        for change in ({"version": "v2"}, {"soc": "other"}, {"image": "wrong"},
                       {"model": "smoke"}, {"sha256": "wrong"}, {"arguments": []}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                path.write_text(json.dumps(dict(original, **change)))
                publish(self.project, self.assets, "v1")
        path.rename(path.with_suffix(".bak"))
        with self.assertRaises(ValueError):
            publish(self.project, self.assets, "v1")
        self.assertEqual(list(self.assets.iterdir()), [])

    def test_graph_and_order(self):
        path = self.project / "outputs/onnx/v1/tinycd/export.json"
        original = json.loads(path.read_text())
        for change in ({"weights": {"sha256": "wrong"}}, {"sha256": "wrong"}):
            path.write_text(json.dumps(dict(original, **change)))
            with self.assertRaises(ValueError):
                prepare(self.project, "v1")
        original["spec"]["inputs"] = dict(reversed(list(original["spec"]["inputs"].items())))
        path.write_text(json.dumps(original))
        with self.assertRaisesRegex(ValueError, "接口"):
            prepare(self.project, "v1")

    def test_resume_without_overwrite(self):
        path = self.assets / om_path("yolo", "v1")
        save(path, b"different")
        with self.assertRaises(ValueError):
            publish(self.project, self.assets, "v1")
        self.assertEqual(path.read_bytes(), b"different")
        with self.assertRaises(ValueError):
            verify(self.assets, "v1")
        path.rename(path.with_suffix(".backup"))
        result = publish(self.project, self.assets, "v1")
        self.assertEqual(result, verify(self.assets, "v1"))

    def test_redirected_index(self):
        publish(self.project, self.assets, "v1")
        index = self.assets / "om_releases"
        saved = self.project / "saved"
        index.rename(saved)
        index.symlink_to(saved, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "链接"):
            verify(self.assets, "v1")

    def test_symlink_rejected(self):
        (self.assets / "tinycd").symlink_to(self.project, target_is_directory=True)
        with self.assertRaises(ValueError):
            publish(self.project, self.assets, "v1")
        self.assertFalse((self.project / "om_v1").exists())
