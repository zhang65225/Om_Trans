"""用模拟 ATC 检查编译参数、失败日志与产物清单，容器内另核对自测图结构。"""

import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from core.atc import arguments, compile_graph


class AtcTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.source = self.folder / "tinycd.onnx"
        self.source.write_bytes(b"fixture")
        self.info = {"sha256": hashlib.sha256(b"fixture").hexdigest(),
                     "spec": {"inputs": {"t1": [1, 3, 512, 512], "t2": [1, 3, 512, 512]}}}

    def test_arguments(self):
        args = arguments(self.source, self.folder / "tinycd", self.info["spec"]["inputs"])
        self.assertIn("--input_shape=t1:1,3,512,512;t2:1,3,512,512", args)
        self.assertIn("--soc_version=Ascend310P1", args)
        self.assertIn("--output_type=FP32", args)

    def test_success(self):
        def simulate(args, **kwargs):
            self.assertEqual(args[2], "atc")
            self.assertEqual(kwargs["cwd"], self.folder)
            (self.folder / "tinycd.om").write_bytes(b"test")
            return subprocess.CompletedProcess(args, 0)

        with patch("core.atc.subprocess.run", side_effect=simulate):
            record = compile_graph(self.source, self.info, self.folder, "test", "v1")
            self.assertEqual(record["sha256"], hashlib.sha256(b"test").hexdigest())
            self.assertEqual(record, json.loads((self.folder / "compile.json").read_text()))
            with self.assertRaises(FileExistsError):
                compile_graph(self.source, self.info, self.folder, "test", "v1")

    def test_refuse_changed_input(self):
        self.source.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "摘要"):
            compile_graph(self.source, self.info, self.folder, "test", "v1")

    def test_failure(self):
        for code in (0, 17):
            with self.subTest(code=code), tempfile.TemporaryDirectory() as temp:
                folder = Path(temp)
                with patch("core.atc.subprocess.run", return_value=subprocess.CompletedProcess([], code)):
                    with self.assertRaises(RuntimeError):
                        compile_graph(self.source, self.info, folder, "test", "v1")
                self.assertFalse((folder / "compile.json").exists())
                self.assertTrue((folder / "atc.log").exists())

    @unittest.skipUnless(find_spec("onnx"), "需要转换镜像的 ONNX")
    def test_smoke_graph(self):
        from stages.run_atc import make_smoke_graph

        path, info = make_smoke_graph(self.folder)
        self.assertEqual(info["operators"], {"Relu": 1})
        self.assertEqual(info["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
