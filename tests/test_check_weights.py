"""在宿主离线验证权重的摘要和结构检查，不访问真实 Docker 和设备。"""

import hashlib
from pathlib import Path
import tempfile
import unittest
import zipfile

from core.weights import inspect_weight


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
