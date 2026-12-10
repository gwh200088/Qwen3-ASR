"""说话人 segmentation 上卡模式：fp16 装 LSTM 包装、fp32 保持 FP32、失败回退。"""

import types
import unittest
from unittest import mock

import torch

from qwen_asr.inference import qwen3_speaker_diarizer as diarizer_mod
from qwen_asr.inference.qwen3_speaker_diarizer import SpeakerDiarizer


class _FakeLstm:
    """最小 LSTM 替身：记录收到的 dtype。"""

    def __init__(self):
        self.received = []

    def forward(self, input, hx=None):  # noqa: ANN001 - 测试替身
        self.received.append(input.dtype)
        return input, (input, input)


class _FakeSeg:
    def __init__(self, model=None, fail_move=False):
        self.model = model
        self.device = torch.device("cpu")
        self.fail_move = fail_move
        self.moves = []

    def to(self, device):  # noqa: ANN001
        if self.fail_move:
            raise RuntimeError("simulated ACL 507018")
        self.moves.append(device)
        return self


class _FakePipeline:
    def __init__(self, seg):
        self._segmentation = seg
        self._embedding = types.SimpleNamespace(device=torch.device("cpu"))
        self.to_calls = []

    def to(self, device):  # noqa: ANN001 - 整条管线搬移不应被调用
        self.to_calls.append(device)
        return self


class SegmentationModeTest(unittest.TestCase):
    def test_fp16_installs_lstm_wrapper(self):
        lstm = torch.nn.LSTM(4, 4)
        seg = _FakeSeg(model=types.SimpleNamespace(modules=lambda: [lstm]))
        state = SpeakerDiarizer._enable_segmentation_npu(
            _FakePipeline(seg), "cpu", "pyanet-fp16"
        )

        self.assertEqual(state, "active")
        self.assertTrue(getattr(lstm, "_qwen_asr_lstm_fp16", False))

    def test_fp32_keeps_weights_untouched(self):
        lstm = torch.nn.LSTM(4, 4)
        seg = _FakeSeg(model=types.SimpleNamespace(modules=lambda: [lstm]))
        pipeline = _FakePipeline(seg)

        state = SpeakerDiarizer._enable_segmentation_npu(
            pipeline, "cpu", "pyanet-fp32"
        )

        self.assertEqual(state, "active")
        self.assertEqual(seg.moves, [torch.device("cpu")])
        self.assertFalse(getattr(lstm, "_qwen_asr_lstm_fp16", False))
        self.assertEqual(pipeline.to_calls, [])  # 整条管线不搬

    def test_fp32_move_failure_returns_fallback(self):
        seg = _FakeSeg(fail_move=True)
        state = SpeakerDiarizer._enable_segmentation_npu(
            _FakePipeline(seg), "cpu", "pyanet-fp32"
        )
        self.assertEqual(state, "fallback")

    def test_unknown_mode_rejected_by_from_pretrained(self):
        fake_pipeline = mock.Mock()
        fake_pipeline.from_pretrained.return_value = types.SimpleNamespace()
        with mock.patch.object(diarizer_mod, "Pipeline", fake_pipeline):
            with self.assertRaises(ValueError):
                SpeakerDiarizer.from_pretrained("dummy", npu_ops="pyanet-fp64")


if __name__ == "__main__":
    unittest.main()
