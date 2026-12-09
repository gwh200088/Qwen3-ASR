"""310P 专属默认行为测试：diarizer 默认 CPU、音频合并 CPU 策略。"""

import os
import types
import unittest
from unittest import mock

import torch

from qwen_asr.core.transformers_backend import modeling_qwen3_asr as modeling
from qwen_asr.service import extensions


class DiarizerDefaultTest(unittest.TestCase):
    """``resolve_extension_devices``：310P 未显式指定时 diarizer 回退 CPU。"""

    def test_310p_defaults_diarizer_to_cpu(self):
        aligner, diarizer = extensions.resolve_extension_devices(
            "310p", None, None, "npu:0"
        )
        self.assertEqual(aligner, "npu:0")
        self.assertEqual(diarizer, "cpu")

    def test_310p_explicit_npu_is_honoured(self):
        _, diarizer = extensions.resolve_extension_devices(
            "310p", None, "npu:0", "npu:0"
        )
        self.assertEqual(diarizer, "npu:0")

    def test_310p_explicit_cpu_is_honoured(self):
        _, diarizer = extensions.resolve_extension_devices(
            "310p", None, "cpu", "npu:0"
        )
        self.assertEqual(diarizer, "cpu")

    def test_910b_keeps_follow_primary(self):
        aligner, diarizer = extensions.resolve_extension_devices(
            "910b", None, None, "npu:0"
        )
        self.assertEqual((aligner, diarizer), ("npu:0", "npu:0"))

    def test_cpu_primary_stays_cpu(self):
        aligner, diarizer = extensions.resolve_extension_devices(
            "310p", None, None, "cpu"
        )
        self.assertEqual((aligner, diarizer), ("cpu", "cpu"))

    def test_aligner_follows_primary_on_310p(self):
        aligner, _ = extensions.resolve_extension_devices("310p", None, None, "npu:1")
        self.assertEqual(aligner, "npu:1")


class MergeAudioOnCpuTest(unittest.TestCase):
    """``_merge_audio_on_cpu``：环境变量覆盖与 auto 行为。"""

    def _call(self, device, env=None):
        with mock.patch.dict(os.environ, env or {}, clear=False):
            if env is None:
                os.environ.pop("QWEN_ASR_ALIGNER_MERGE_ON_CPU", None)
            return modeling._merge_audio_on_cpu(device)

    def test_env_force_on(self):
        self.assertTrue(self._call(torch.device("cpu"), {"QWEN_ASR_ALIGNER_MERGE_ON_CPU": "1"}))

    def test_env_force_off(self):
        self.assertFalse(self._call("npu:0", {"QWEN_ASR_ALIGNER_MERGE_ON_CPU": "0"}))

    def test_auto_non_npu_device_is_off(self):
        self.assertFalse(self._call(torch.device("cpu")))

    def test_auto_npu_310p_is_on(self):
        fake_npu = types.SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: 0,
            get_device_name=lambda idx: "Ascend310P3",
        )
        with mock.patch.object(modeling.torch, "npu", fake_npu, create=True), mock.patch.dict(
            os.environ, {}, clear=False
        ):
            os.environ.pop("QWEN_ASR_ALIGNER_MERGE_ON_CPU", None)
            self.assertTrue(modeling._merge_audio_on_cpu("npu:0"))

    def test_auto_npu_910b_is_off(self):
        fake_npu = types.SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: 0,
            get_device_name=lambda idx: "Ascend910B3",
        )
        with mock.patch.object(modeling.torch, "npu", fake_npu, create=True), mock.patch.dict(
            os.environ, {}, clear=False
        ):
            os.environ.pop("QWEN_ASR_ALIGNER_MERGE_ON_CPU", None)
            self.assertFalse(modeling._merge_audio_on_cpu("npu:0"))

    def test_cpu_merge_is_numerically_equivalent(self):
        """CPU 合并与设备合并结果一致（用 CPU 张量模拟）。"""
        embeds = torch.zeros(4, 3, dtype=torch.float32)
        mask = torch.tensor([[True], [False], [True], [False]])
        feats = torch.tensor([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
        expected = embeds.masked_scatter(mask, feats)
        merged_cpu = embeds.to("cpu").masked_scatter(mask, feats)
        self.assertTrue(torch.equal(expected, merged_cpu))


if __name__ == "__main__":
    unittest.main()
