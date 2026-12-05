# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
"""Ascend 设备/profile 纯逻辑单测（fake torch，无 NPU/CUDA 依赖）。

运行：``python -m unittest tests.test_ascend_profiles -v``
"""

import types
import unittest
from unittest import mock

from qwen_asr.service import device as device_mod
from qwen_asr.service.extensions import should_inject_gmu


class _FakeNpu:
    def __init__(self, available=True, name="Ascend310P3"):
        self._available = available
        self._name = name
        self.calls = []

    def is_available(self):
        return self._available

    def get_device_name(self, index=0):
        return self._name

    def mem_get_info(self, index):
        self.calls.append(("mem_get_info", index))
        return 3 * 1024 ** 3, 48 * 1024 ** 3

    def empty_cache(self):
        self.calls.append(("empty_cache",))


class _FakeCuda:
    def __init__(self, available=True):
        self._available = available
        self.calls = []

    def is_available(self):
        return self._available

    def mem_get_info(self, index):
        self.calls.append(("mem_get_info", index))
        return 2 * 1024 ** 3, 24 * 1024 ** 3

    def empty_cache(self):
        self.calls.append(("empty_cache",))


def _fake_torch(npu=None, cuda=None):
    return types.SimpleNamespace(npu=npu, cuda=cuda)


class DeviceProfileTest(unittest.TestCase):
    def test_profiles_match_ascend_constraints(self):
        p310 = device_mod.profile_by_name("310p")
        self.assertEqual(p310.asr_chunk_seconds, 120)
        self.assertEqual(p310.align_chunk_seconds, 120)
        self.assertEqual(p310.max_asr_tokens, 512)
        self.assertEqual(p310.aligner_dtype, "float16")
        self.assertEqual(p310.max_model_len, 4096)
        self.assertEqual(p310.vllm_dtype, "float16")

        p910 = device_mod.profile_by_name("910b")
        self.assertEqual(p910.asr_chunk_seconds, 180)
        self.assertEqual(p910.max_asr_tokens, 4096)
        self.assertEqual(p910.aligner_dtype, "bfloat16")
        self.assertEqual(p910.max_model_len, 8192)
        self.assertIsNone(p910.vllm_dtype)

        with self.assertRaises(ValueError):
            device_mod.profile_by_name("310")

    def test_device_name_normalization(self):
        self.assertEqual(device_mod.normalize_device("cpu"), "cpu")
        self.assertEqual(device_mod.normalize_device("NPU"), "npu:0")
        self.assertEqual(device_mod.normalize_device(" npu:1 "), "npu:1")
        self.assertEqual(device_mod.normalize_device("cuda"), "cuda:0")
        self.assertEqual(device_mod.normalize_device(None, default="cpu"), "cpu")
        self.assertEqual(device_mod.normalize_device("auto", default="cpu"), "cpu")
        self.assertEqual(device_mod.device_vendor("npu:1"), "npu")
        self.assertEqual(device_mod.device_index("npu:0"), 0)
        self.assertEqual(device_mod.device_index("cuda:3"), 3)
        self.assertIsNone(device_mod.device_index("cpu"))
        self.assertIsNone(device_mod.device_index("npu:x"))

    def test_detect_vendor_prefers_npu(self):
        fake = _fake_torch(npu=_FakeNpu(True), cuda=_FakeCuda(True))
        with mock.patch.object(device_mod, "_torch", return_value=fake):
            self.assertEqual(device_mod.detect_vendor(), "npu")
            self.assertEqual(device_mod.primary_device(), "npu:0")

    def test_auto_profile_by_npu_name(self):
        fake = _fake_torch(npu=_FakeNpu(True, "Ascend310P3"))
        with mock.patch.object(device_mod, "_torch", return_value=fake):
            self.assertEqual(device_mod.detect_device_profile_name(), "310p")
            self.assertEqual(device_mod.resolve_profile("auto").name, "310p")

        fake = _fake_torch(npu=_FakeNpu(True, "Ascend910B4"))
        with mock.patch.object(device_mod, "_torch", return_value=fake):
            self.assertEqual(device_mod.detect_device_profile_name(), "910b")
            self.assertEqual(device_mod.resolve_profile(None).name, "910b")

        fake = _fake_torch(npu=_FakeNpu(False, "Ascend310P3"))
        with mock.patch.object(device_mod, "_torch", return_value=fake):
            self.assertEqual(device_mod.detect_device_profile_name(), "generic")

    def test_mem_info_dispatch(self):
        npu = _FakeNpu(True)
        with mock.patch.object(device_mod, "_torch", return_value=_fake_torch(npu=npu)):
            self.assertEqual(device_mod.mem_get_info("npu:0"), (3 * 1024 ** 3, 48 * 1024 ** 3))
        self.assertIn(("mem_get_info", 0), npu.calls)

        cuda = _FakeCuda(True)
        with mock.patch.object(device_mod, "_torch", return_value=_fake_torch(cuda=cuda)):
            self.assertEqual(device_mod.mem_get_info("cuda:0"), (2 * 1024 ** 3, 24 * 1024 ** 3))
        self.assertIn(("mem_get_info", 0), cuda.calls)

        self.assertIsNone(device_mod.mem_get_info("cpu"))

    def test_mem_info_failure_returns_none(self):
        class _Broken:
            def is_available(self):
                return True

            def mem_get_info(self, index):
                raise RuntimeError("driver not ready")

            def get_device_name(self, index=0):
                return "Ascend910B"

        with mock.patch.object(device_mod, "_torch", return_value=_fake_torch(npu=_Broken())):
            self.assertIsNone(device_mod.mem_get_info("npu:0"))

    def test_empty_cache_dispatch(self):
        npu = _FakeNpu(True)
        with mock.patch.object(device_mod, "_torch", return_value=_fake_torch(npu=npu, cuda=_FakeCuda(True))):
            device_mod.empty_cache()
        self.assertIn(("empty_cache",), npu.calls)

        class _BrokenNpu(_FakeNpu):
            def empty_cache(self):
                raise RuntimeError("boom")

        with mock.patch.object(device_mod, "_torch", return_value=_fake_torch(npu=_BrokenNpu(True))):
            device_mod.empty_cache()  # 不应抛异常

    def test_gmu_injection_uses_primary_device(self):
        self.assertTrue(should_inject_gmu("npu:0", "cpu", False, primary="npu:0"))
        self.assertFalse(should_inject_gmu("npu:1", "cpu", False, primary="npu:0"))
        self.assertFalse(should_inject_gmu("npu:0", "cpu", True, primary="npu:0"))
        self.assertTrue(should_inject_gmu("cuda:0", "cpu", False, primary="cuda:0"))

    def test_scheduler_reexports_device_helpers(self):
        from qwen_asr.service import scheduler

        self.assertIs(scheduler.normalize_device, device_mod.normalize_device)
        self.assertIs(scheduler.device_index, device_mod.device_index)


class DetectionTest(unittest.TestCase):
    """torch_npu 导入兜底与探测报告（fake torch，无 NPU 依赖）。"""

    def test_npu_available_imports_torch_npu_when_missing(self):
        fake_torch = types.SimpleNamespace(cuda=None)

        def _import():
            fake_torch.npu = _FakeNpu(True, "Ascend910B")
            return True

        with mock.patch.object(device_mod, "_torch", return_value=fake_torch), mock.patch.object(
            device_mod, "torch_npu_importable", side_effect=_import
        ):
            self.assertTrue(device_mod.npu_available())

    def test_detection_report_fields_and_npu_values(self):
        fake = _fake_torch(npu=_FakeNpu(True, "Ascend310P3"), cuda=_FakeCuda(False))
        with mock.patch.object(device_mod, "_torch", return_value=fake), mock.patch.object(
            device_mod, "torch_npu_importable", return_value=True
        ):
            report = device_mod.detection_report()
        self.assertTrue(report["torchNpuImportable"])
        self.assertTrue(report["npuAvailable"])
        self.assertFalse(report["cudaAvailable"])
        self.assertEqual(report["vendor"], "npu")
        self.assertEqual(report["primaryDevice"], "npu:0")
        self.assertEqual(report["profile"], "310p")
        self.assertEqual(report["npuDeviceName"], "Ascend310P3")

    def test_detection_report_without_torch(self):
        with mock.patch.object(device_mod, "_torch", return_value=None), mock.patch.object(
            device_mod, "torch_npu_importable", return_value=False
        ):
            report = device_mod.detection_report()
        self.assertEqual(report["vendor"], "cpu")
        self.assertEqual(report["primaryDevice"], "cpu")
        self.assertIsNone(report["torch"])
        self.assertFalse(report["torchNpuImportable"])


if __name__ == "__main__":
    unittest.main()
