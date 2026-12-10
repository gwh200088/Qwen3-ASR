"""多设备缓存回收：逐个 set_device 清理并恢复原设备。"""

import types
import unittest
from unittest import mock

from qwen_asr.service import device as device_mod


class _FakeNpu:
    def __init__(self):
        self.current = 0
        self.calls = []

    def empty_cache(self):
        self.calls.append(("empty", self.current))

    def current_device(self):
        return self.current

    def set_device(self, index):
        self.current = index

    def mem_get_info(self, index):
        return (1, 1)


class EmptyCacheTest(unittest.TestCase):
    def _torch(self, npu):
        return types.SimpleNamespace(npu=npu)

    def test_multi_device_clears_each_and_restores(self):
        npu = _FakeNpu()
        with mock.patch.object(
            device_mod, "detect_vendor", return_value="npu"
        ), mock.patch.object(device_mod, "_torch", return_value=self._torch(npu)):
            device_mod.empty_cache(["npu:1", "cpu", "npu:1"])

        self.assertEqual(npu.calls, [("empty", 1)])
        self.assertEqual(npu.current, 0)  # 恢复到原设备

    def test_without_devices_clears_current_only(self):
        npu = _FakeNpu()
        with mock.patch.object(
            device_mod, "detect_vendor", return_value="npu"
        ), mock.patch.object(device_mod, "_torch", return_value=self._torch(npu)):
            device_mod.empty_cache()

        self.assertEqual(npu.calls, [("empty", 0)])

    def test_cpu_vendor_is_noop(self):
        with mock.patch.object(
            device_mod, "detect_vendor", return_value="cpu"
        ), mock.patch.object(device_mod, "_torch") as fake_torch:
            device_mod.empty_cache(["npu:0"])
        fake_torch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
