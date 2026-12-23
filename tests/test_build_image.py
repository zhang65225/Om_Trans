"""用临时归档检查版本保护、入口和基础层保真，不访问真实 Docker 或设备。"""

import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from deploy import build_image as build


class BuildTests(unittest.TestCase):
    """固定一份小型基础包，使用实际部署脚本构造独立转换层。"""

    def setUp(self):
        """用测试用摘要替换真实基础包和 wheel 摘要。"""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.base = self.folder / build.BASE_NAME
        self.wheel = self.folder / build.WHEEL
        self.wheel.parent.mkdir()
        self.dest = self.folder / "releases"
        self.target = self.dest / "test"
        with zipfile.ZipFile(self.wheel, "w") as wheel:
            wheel.writestr("torchvision/_C.so", b"test")
        cfg = dict(os="linux", architecture="arm64", rootfs=dict(diff_ids=["id"] * 14),
                   history=[], config=dict(Env=["PYTHONPATH=/cann", "PATH=/bin", "TORCH_DEVICE_BACKEND_AUTOLOAD=1"]))
        raw = json.dumps(cfg).encode()
        layers = [f"{i:02d}/layer.tar.gz" for i in range(14)]
        with tarfile.open(self.base, "w") as tar:
            build.add(tar, "config.json", raw)
            for name in layers:
                build.add(tar, name, name.encode())
            build.add(tar, "manifest.json", json.dumps([dict(Config="config.json", Layers=layers)]).encode())
        patches = patch.multiple(build, BASE_ID=hashlib.sha256(raw).hexdigest(),
                                 BASE_SHA=build.digest(self.base), WHEEL_SHA256=build.digest(self.wheel))
        patches.start()
        self.addCleanup(patches.stop)

    def test_roundtrip(self):
        """镜像入口只做检查，显式选用固化依赖，版本已存在时不覆盖。"""
        info = build.release("build", "test", self.folder, self.dest)
        self.assertEqual(info, build.release("verify", "test", self.folder, self.dest))
        with self.assertRaises(FileExistsError):
            build.release("build", "test", self.folder, self.dest)
        with tarfile.open(self.target / "converter.tar") as tar:
            m, = json.load(tar.extractfile("manifest.json"))
            self.assertEqual(m["RepoTags"], ["om-converter:test"])
            self.assertEqual(len(m["Layers"]), 15)
            settings = json.load(tar.extractfile(m["Config"]))["config"]
            self.assertEqual(settings["Cmd"], ["check"])
            self.assertEqual(settings["Entrypoint"], ["/bin/bash", "/opt/om_converter/deploy/entry.sh"])
            self.assertIn("PYTHONPATH=/opt/om_converter/vendor:/cann", settings["Env"])
            self.assertIn("TORCH_DEVICE_BACKEND_AUTOLOAD=0", settings["Env"])
            self.assertNotIn("TORCH_DEVICE_BACKEND_AUTOLOAD=1", settings["Env"])
            data = tar.extractfile(build.EXTRA).read()
            with tarfile.open(fileobj=io.BytesIO(data)) as layer:
                expected = ["opt/om_converter/deploy/" + name for name in build.FILES]
                self.assertEqual(layer.getnames(), expected + ["opt/om_converter/vendor/torchvision/_C.so"])
                self.assertEqual(layer.getmember(expected[0]).mode, 0o755)

    def test_corruption(self):
        """即使版本记录仍在，基础层和转换层的单字节损坏也必须检出。"""
        build.release("build", "test", self.folder, self.dest)
        path = self.target / "converter.tar"
        for name in ("06/layer.tar.gz", build.EXTRA):
            with tarfile.open(path) as tar:
                offset = tar.getmember(name).offset_data
            with path.open("r+b") as stream:
                stream.seek(offset)
                first = stream.read(1)
                stream.seek(offset)
                stream.write(bytes([first[0] ^ 1]))
                stream.flush()
                with self.assertRaises(ValueError):
                    build.release("verify", "test", self.folder, self.dest)
                stream.seek(offset)
                stream.write(first)

    def test_reject(self):
        """拒绝越界输出、被替换的依赖和基础归档。"""
        with self.assertRaises(ValueError):
            build.release("build", "../bad", self.folder, self.dest)
        self.wheel.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "TorchVision"):
            build.release("build", "test", self.folder, self.dest)
        self.base.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "基础归档"):
            build.release("build", "test", self.folder, self.dest)
        self.assertFalse(self.target.exists())
