"""转换镜像内的结构回归测试。宿主没有 Torch 时仅运行标准库测试。"""

from importlib.util import find_spec
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = Path("/weights")


@unittest.skipUnless(find_spec("torch") and WEIGHTS.is_dir(), "需要转换容器及两份只读权重")
class NetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.specs = json.loads((ROOT / "config/weights.json").read_text())

    def test_load_both(self):
        """用原始文件验证状态字典，只有构建和加载，不执行模型前向。"""
        from core.networks import load_network
        for name in ("tinycd", "yolo"):
            with self.subTest(model=name):
                spec = self.specs[name]
                net, report = load_network(name, WEIGHTS / spec["file"], spec)
                print(name, report)
                self.assertFalse(any(m.training for m in net.modules()))
                self.assertTrue(all(p.device.type == "cpu" for p in net.parameters()))
                self.assertEqual(report["state_keys"], len(net.state_dict()))
                self.assertEqual(report["state_keys"], {"tinycd": 279, "yolo": 792}[name])

    def test_backbone(self):
        """只构建 TorchVision 的 B4 作为参照，核对卷积及归一化参数，不下载权重。"""
        from torch import nn
        from torchvision.models import efficientnet_b4
        from models.tinycd.network import backbone

        reference = efficientnet_b4(weights=None).features[:4]
        local = backbone()
        self.assertEqual(list(reference.state_dict()), list(local.state_dict()))
        for path, layer in reference.named_modules():
            if isinstance(layer, (nn.Conv2d, nn.BatchNorm2d)):
                expected = local.get_submodule(path)
                self.assertIs(type(layer), type(expected))
                self.assertEqual(layer.extra_repr(), expected.extra_repr(), path)

    def test_digest_checked_again(self):
        from core.networks import load_network
        spec = self.specs["tinycd"]
        with self.assertRaisesRegex(ValueError, "SHA256"):
            load_network("tinycd", WEIGHTS / spec["file"], dict(spec, sha256="0" * 64))

    def test_graph_mismatch(self):
        """即使所有参数尺寸不变，也要拒绝错误的路由、类别或无参数运算。"""
        from models.yolo.checkpoint import compare_graph
        from models.yolo.network import OBBModel
        import torch

        saved, local = OBBModel(), OBBModel()
        saved.names = ["plane", "ship"] + [""] * 13
        saved.yaml = {"end2end": True}
        saved.model[-1].stride = torch.tensor([8, 16, 32])
        compare_graph(saved, local)
        saved.model[12].f = [-1, 4]
        with self.assertRaisesRegex(ValueError, "12.f"):
            compare_graph(saved, local)
        saved.model[12].f = [-1, 6]
        saved.model[11].mode = "bilinear"
        with self.assertRaisesRegex(ValueError, "11.mode"):
            compare_graph(saved, local)
        saved.names[0] = "ship"
        with self.assertRaisesRegex(ValueError, "索引"):
            compare_graph(saved, local)
