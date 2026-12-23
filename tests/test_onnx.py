"""在转换容器用无参数测试图验证 ONNX 导出和静态检查，宿主缺少依赖时跳过。"""

from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(find_spec("torch") and find_spec("onnx"), "需要转换镜像中的 Torch 和 ONNX")
class GraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        import onnx
        from core.onnx_graph import export_graph

        print("ONNX_TOOLS", torch.__version__, onnx.__version__)
        cls.specs = json.loads((ROOT / "config/onnx.json").read_text())
        cls.data = {}

        class Pair(torch.nn.Module):
            """模拟两期输入和单通道输出，只用于导出器跟踪。"""

            def forward(self, t1, t2):
                return (t1 - t2).mean(dim=1, keepdim=True).sigmoid()

        class Pyramid(torch.nn.Module):
            """模拟三个固定尺度输出，避开实际检测网络和参数。"""

            def forward(self, images):
                plane = images.mean(dim=1, keepdim=True)
                return tuple(torch.nn.functional.avg_pool2d(plane, s).repeat(1, 20, 1, 1)
                             for s in (8, 16, 32))

        cls.pair_type = Pair
        with tempfile.TemporaryDirectory() as temp:
            for name, net in (("tinycd", Pair()), ("yolo", Pyramid())):
                path = Path(temp) / f"{name}.onnx"
                export_graph(net, cls.specs[name], path)
                cls.data[name] = path.read_bytes()

    def test_contracts(self):
        """验证两种接口，测试图只经 ONNX 检查器，不交给运行时。"""
        from core.onnx_graph import check_graph

        for name, data in self.data.items():
            with self.subTest(model=name):
                result = check_graph(data, self.specs[name])
                self.assertGreater(result["nodes"], 0)
                print("ONNX_INTERFACE_OK", name, json.dumps(self.specs[name]))

    def test_wrong_ports(self):
        import onnx
        from core.onnx_graph import check_graph

        spec = self.specs["yolo"]
        data = self.data["yolo"]
        reversed_ports = dict(reversed(list(spec["outputs"].items())))
        with self.assertRaisesRegex(ValueError, "顺序"):
            check_graph(data, dict(spec, outputs=reversed_ports))
        with self.assertRaisesRegex(ValueError, "opset"):
            check_graph(data, dict(spec, opset=99))
        model = onnx.load_model_from_string(data)
        port = model.graph.output[0].type.tensor_type
        port.shape.dim[0].dim_param = "batch"
        with self.assertRaisesRegex(ValueError, "维度"):
            check_graph(model.SerializeToString(), spec)
        port.elem_type = onnx.TensorProto.FLOAT16
        with self.assertRaisesRegex(ValueError, "FP32"):
            check_graph(model.SerializeToString(), spec)

    def test_disconnected_input(self):
        import onnx
        from core.onnx_graph import check_graph

        model = onnx.load_model_from_string(self.data["tinycd"])
        for node in model.graph.node:
            for index, name in enumerate(node.input):
                if name == "t2":
                    node.input[index] = "t1"
        with self.assertRaisesRegex(ValueError, "缺少输入连接"):
            check_graph(model.SerializeToString(), self.specs["tinycd"])

    def test_export_record(self):
        """用无参数测试网络核验导出记录生成、回读和禁止重复覆盖。"""
        from types import SimpleNamespace
        from core.onnx_graph import export_model, check_model

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "weights.json").write_text('{"tinycd":{"file":"unused","sha256":"fixture"}}')
            (folder / "onnx.json").write_text(json.dumps(self.specs))
            stub = SimpleNamespace(load_network=lambda *_: (self.pair_type(), {"sha256": "fixture"}))
            with patch.dict("sys.modules", {"core.networks": stub}):
                record = export_model("tinycd", folder, folder, folder, "test", "v1")
                with self.assertRaises(FileExistsError):
                    export_model("tinycd", folder, folder, folder, "test", "v1")
            self.assertEqual(check_model("tinycd", folder, folder, "test", "v1")["sha256"], record["sha256"])

    def test_manifest(self):
        """用测试图模拟已导出的文件，拒绝不同镜像、不同原件或被改写的文件。"""
        import hashlib
        from core.onnx_graph import check_model

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            data = self.data["tinycd"]
            path = folder / "tinycd.onnx"
            path.write_bytes(data)
            record = {"version": "v1", "model": "tinycd", "file": path.name, "image": "test",
                      "weights": {"sha256": "original"}, "spec": self.specs["tinycd"],
                      "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            (folder / "export.json").write_text(json.dumps(record))
            (folder / "onnx.json").write_text(json.dumps(self.specs))
            (folder / "weights.json").write_text(json.dumps({"tinycd": record["weights"]}))
            check_model("tinycd", folder, folder, "test", "v1")
            with self.assertRaisesRegex(ValueError, "导出记录"):
                check_model("tinycd", folder, folder, "wrong", "v1")
            with self.assertRaisesRegex(ValueError, "导出记录"):
                check_model("tinycd", folder, folder, "test", "v2")
            spec = record["spec"]
            reversed_ports = dict(reversed(list(spec["inputs"].items())))
            changed = dict(record, spec=dict(spec, inputs=reversed_ports))
            (folder / "export.json").write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "顺序"):
                check_model("tinycd", folder, folder, "test", "v1")
            (folder / "export.json").write_text(json.dumps(record))
            path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
            with self.assertRaisesRegex(ValueError, "摘要"):
                check_model("tinycd", folder, folder, "test", "v1")
            (folder / "weights.json").write_text('{"tinycd":{"sha256":"other"}}')
            with self.assertRaisesRegex(ValueError, "导出记录"):
                check_model("tinycd", folder, folder, "test", "v1")
