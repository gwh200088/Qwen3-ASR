# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
"""对齐器加载加固单测：dtype/attn 传参、回退保留 dtype/attn、CPU 强制 fp32。

运行：``python -m unittest tests.test_aligner_loading -v``
"""

import unittest
from unittest import mock

from qwen_asr.inference.qwen3_forced_aligner import Qwen3ForcedAligner
from qwen_asr.service import extensions as ext_mod


class _FakeParam:
    def __init__(self, device="npu:0", dtype="float16"):
        self.device = device
        self.dtype = dtype


class _FakeModel:
    def __init__(self):
        self.moved_to = None
        self._param = _FakeParam()

    def parameters(self):
        return iter([self._param])

    def to(self, device):
        self.moved_to = device
        return self


class _FakeAligner:
    def __init__(self):
        self.model = _FakeModel()


class AlignerLoadingTest(unittest.TestCase):
    def _run(self, device, dtype, attn, first_fails=False):
        """执行 _load_aligner 并返回 (aligner, 两次调用记录)。"""
        calls = []

        def _fake_from_pretrained(name, **kwargs):
            calls.append({"name": name, "kwargs": dict(kwargs)})
            if first_fails and len(calls) == 1:
                raise RuntimeError("device_map not supported for npu")
            return _FakeAligner()

        with mock.patch.object(Qwen3ForcedAligner, "from_pretrained", _fake_from_pretrained):
            aligner = ext_mod._load_aligner("aligner-dir", device, dtype=dtype, attn=attn)
        return aligner, calls

    def test_device_map_path_passes_dtype_and_attn(self):
        import torch

        _aligner, calls = self._run("npu:0", "float16", "sdpa")
        self.assertEqual(len(calls), 1)
        kwargs = calls[0]["kwargs"]
        self.assertEqual(kwargs["device_map"], "npu:0")
        self.assertEqual(kwargs["dtype"], torch.float16)
        self.assertEqual(kwargs["attn_implementation"], "sdpa")

    def test_fallback_keeps_dtype_and_attn_and_moves_model(self):
        import torch

        aligner, calls = self._run("npu:0", "float16", "sdpa", first_fails=True)
        self.assertEqual(len(calls), 2, "device_map 失败后应回退一次")
        fallback = calls[1]["kwargs"]
        self.assertNotIn("device_map", fallback)
        self.assertEqual(fallback["dtype"], torch.float16, "回退不得丢失 dtype")
        self.assertEqual(fallback["attn_implementation"], "sdpa", "回退不得丢失 attn")
        self.assertEqual(aligner.model.moved_to, "npu:0")

    def test_cpu_forces_float32(self):
        import torch

        _aligner, calls = self._run("cpu", "bfloat16", "sdpa")
        self.assertEqual(calls[0]["kwargs"]["dtype"], torch.float32)

    def test_auto_dtype_defaults_to_bfloat16(self):
        import torch

        _aligner, calls = self._run("npu:0", "auto", "sdpa")
        self.assertEqual(calls[0]["kwargs"]["dtype"], torch.bfloat16)

    def test_attn_auto_not_forwarded(self):
        _aligner, calls = self._run("npu:0", "float16", "auto")
        self.assertNotIn("attn_implementation", calls[0]["kwargs"])

    def test_invalid_attn_rejected(self):
        with self.assertRaises(ValueError):
            self._run("npu:0", "float16", "flash_attention_2")

    def test_invalid_dtype_rejected(self):
        with self.assertRaises(ValueError):
            self._run("npu:0", "float8", "sdpa")


if __name__ == "__main__":
    unittest.main()
