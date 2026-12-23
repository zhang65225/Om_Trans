"""离线验证转换基础检查，不调用真实 Docker 或硬件。"""

import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from deploy import check_base, check_export_deps


class BaseTests(unittest.TestCase):
    """检查入口隔离、ATC 校验和失败传播。"""

    def test_entry(self):
        """宿主入口仅发送检查源码，拒绝错误平台并保留容器退出码。"""
        deploy = Path(__file__).resolve().parents[1] / "deploy"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            docker = root / "docker"
            docker.write_text("""#!/bin/bash
set -eu
[[ $1 == --host && $2 == unix:///var/run/docker.sock ]]
case "$3" in
    image) echo "$PLATFORM" ;;
    run) printf '%s\\n' "$@" > args; cat > payload; exit 42 ;;
    *) exit 93 ;;
esac
""")
            docker.chmod(0o755)
            env = dict(PATH=f"{folder}:{os.environ['PATH']}", PLATFORM="linux/amd64")
            cmd = ["bash", deploy / "check_base.sh"]
            result = subprocess.run(cmd, env=env, cwd=root, capture_output=True)
            self.assertEqual(result.returncode, 1)
            self.assertFalse((root / "args").exists())
            env["PLATFORM"] = "linux/arm64"
            result = subprocess.run(cmd, env=env, cwd=root, capture_output=True)
            self.assertEqual(result.returncode, 42)
            self.assertEqual((root / "payload").read_bytes(), (deploy / "check_base.py").read_bytes())
            args = (root / "args").read_text().splitlines()
            self.assertEqual(args[args.index("--network") + 1], "none")
            for option in ("--read-only", "--rm", "--pull=never", "TORCH_DEVICE_BACKEND_AUTOLOAD=0"):
                self.assertIn(option, args)
            driver = "/usr/local/Ascend/driver/lib64"
            self.assertEqual(args.count("--mount"), 1)
            self.assertEqual(args[args.index("--mount") + 1], f"type=bind,src={driver},dst={driver},readonly")
            self.assertNotIn("exec", args[args.index("--tmpfs") + 1].split(","))
            for option in ("--device", "--privileged", "-v", "--volume"):
                self.assertNotIn(option, args)
            result = subprocess.run(cmd + ["--export-deps"], env=env, cwd=root, capture_output=True)
            self.assertEqual(result.returncode, 42)
            self.assertEqual((root / "payload").read_bytes(), (deploy / "check_export_deps.py").read_bytes())
            args = (root / "args").read_text().splitlines()
            self.assertEqual(args.count("--mount"), 1)
            self.assertTrue(args[args.index("--mount") + 1].endswith(".whl,dst=/torchvision.whl,readonly"))
            self.assertIn("exec", args[args.index("--tmpfs") + 1].split(","))
            self.assertNotIn("--device", args)
            self.assertNotIn(driver, " ".join(args))
            self.assertEqual(subprocess.run(cmd + ["--unknown"], env=env, cwd=root, capture_output=True).returncode, 2)

    def test_wheel(self):
        """摘要不符时不解压，已有目录不得覆盖。"""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            wheel = root / "test.whl"
            vendor = root / "vendor"
            with zipfile.ZipFile(wheel, "w") as archive:
                archive.writestr("torchvision/test", b"sample")
            with self.assertRaisesRegex(ValueError, "摘要"):
                check_export_deps.prepare_vendor(wheel, vendor)
            self.assertFalse(vendor.exists())
            digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
            with patch.object(check_export_deps, "WHEEL_SHA256", digest):
                check_export_deps.prepare_vendor(wheel, vendor)
                self.assertEqual((vendor / "torchvision/test").read_bytes(), b"sample")
                with self.assertRaises(FileExistsError):
                    check_export_deps.prepare_vendor(wheel, vendor)

    def test_atc(self):
        """缺少 ONNX 插件或帮助命令失败均须阻断通过标志。"""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            atc = root / "atc"
            plugin = root / "opp/built-in/framework/onnx/libops_all_onnx_plugin.so"
            plugin.parent.mkdir(parents=True)
            driver = root / "driver"
            driver.mkdir()
            atc.write_text('#!/bin/bash\n[[ $LD_LIBRARY_PATH == "$EXPECTED" ]] || exit 127\necho --soc_version\n')
            atc.chmod(0o755)
            with patch.object(check_base, "CANN", root), patch.object(check_base, "DRIVER", driver), \
                    patch.dict(os.environ, PATH=folder, ASCEND_OPP_PATH=str(root / "opp"),
                               LD_LIBRARY_PATH="/cann:/opp", EXPECTED=f"{driver}:/cann:/opp"):
                with self.assertRaisesRegex(RuntimeError, "插件"):
                    check_base.check_atc()
                plugin.write_bytes(b"test")
                with self.assertRaisesRegex(RuntimeError, "libascend_hal.so"):
                    check_base.check_atc()
                (driver / "libascend_hal.so").write_bytes(b"test")
                check_base.check_atc()
                self.assertEqual(os.environ["LD_LIBRARY_PATH"], "/cann:/opp")
                del os.environ["LD_LIBRARY_PATH"]
                os.environ["EXPECTED"] = str(driver)
                check_base.check_atc()
                self.assertNotIn("LD_LIBRARY_PATH", os.environ)
                atc.write_text("#!/bin/bash\necho --soc_version\nexit 3\n")
                with self.assertRaisesRegex(RuntimeError, "退出码 3"):
                    check_base.check_atc()

    def test_partial_failure(self):
        """一组失败时仍检查另一组，同时返回非零退出码。"""
        with patch.object(check_base, "check_atc", autospec=True, side_effect=RuntimeError("模拟错误")), \
                patch.object(check_base, "check_export_tools") as export, \
                patch("builtins.print") as output, self.assertRaises(SystemExit) as caught:
            check_base.main()
        self.assertEqual(caught.exception.code, 1)
        export.assert_called_once_with()
        self.assertNotIn("CONVERTER_BASE_OK", str(output.call_args_list))
