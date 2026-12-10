"""阶段耗时日志的设备标签（说话人回退后必须展示 cpu）。"""

import logging
import unittest
from types import SimpleNamespace

from qwen_asr.service import middleware as mw


class PackageLoggingTest(unittest.TestCase):
    def test_package_logger_has_own_handler(self):
        from qwen_asr.service import ascend_app  # noqa: F401 - 触发包级 handler 安装

        package = logging.getLogger("qwen_asr")
        self.assertIsNotNone(getattr(package, "_qwen_asr_handler", None))
        self.assertFalse(package.propagate)
        self.assertLessEqual(package.level, logging.INFO)


class StageDeviceLabelTest(unittest.TestCase):
    def test_stage_device_none_is_cpu(self):
        self.assertEqual(mw._stage_device(None), "cpu")
        self.assertEqual(mw._stage_device(""), "cpu")
        self.assertEqual(mw._stage_device("npu:0"), "npu:0")

    def test_diarizer_active_splits_segmentation_and_embedding(self):
        ext = SimpleNamespace(diarizer_device="npu:0", diarizer_npu_ops_state="active")
        self.assertEqual(
            mw._diarizer_stage_device(ext),
            "npu:0(segmentation)+cpu(embedding/clustering)",
        )

    def test_diarizer_fallback_reports_cpu(self):
        ext = SimpleNamespace(diarizer_device="npu:0", diarizer_npu_ops_state="fallback")
        self.assertEqual(mw._diarizer_stage_device(ext), "cpu(fallback)")

    def test_diarizer_off_uses_configured_device(self):
        ext = SimpleNamespace(diarizer_device="cpu", diarizer_npu_ops_state="off")
        self.assertEqual(mw._diarizer_stage_device(ext), "cpu")

    def test_diarizer_off_with_explicit_npu_means_full_pipeline(self):
        ext = SimpleNamespace(diarizer_device="npu:0", diarizer_npu_ops_state="off")
        self.assertEqual(mw._diarizer_stage_device(ext), "npu:0")

    def test_live_state_wins_over_load_time_snapshot(self):
        ext = SimpleNamespace(
            diarizer=SimpleNamespace(_npu_ops_state="fallback"),
            diarizer_device="npu:0",
            diarizer_npu_ops_state="active",
        )
        self.assertEqual(mw._diarizer_stage_device(ext), "cpu(fallback)")

    def test_diarizer_missing_attrs_defaults_cpu(self):
        self.assertEqual(mw._diarizer_stage_device(SimpleNamespace()), "cpu")


if __name__ == "__main__":
    unittest.main()
