# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
"""ASR prompt 模式、占位符校验、音频负载规范化与回退重试单测。

运行：``python -m unittest tests.test_asr_prompt -v``
"""

import asyncio
import sys
import types
import unittest
from unittest import mock

import numpy as np

from qwen_asr.service import middleware as mw


class _FakeTokenizer:
    audio_token = "<|audio_pad|>"
    audio_bos_token = "<|audio_start|>"
    audio_eos_token = "<|audio_end|>"


class _FakeProcessor:
    """最小 processor：chat template 产出含一个音频占位符的 prompt。"""

    def __init__(self):
        self.tokenizer = _FakeTokenizer()

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
        context = messages[0]["content"]
        # 带 repo 标记，便于与 vllm 最小模板区分（真实 chat template 由模型目录提供）
        return (
            "<<repo-template>>"
            "<|im_start|>system\n"
            + context
            + "<|im_end|>\n"
            + "<|im_start|>user\n"
            + "<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n"
            + "<|im_start|>assistant\n"
        )


class PromptModeTest(unittest.TestCase):
    def setUp(self):
        self.processor = _FakeProcessor()

    def test_repo_prompt_has_single_audio_slot(self):
        prompt = mw.build_asr_prompt(self.processor, "ctx", None, mode="repo")
        self.assertEqual(prompt.count("<|audio_pad|>"), 1)
        mw.validate_audio_slots(prompt, self.processor, expected=1)

    def test_vllm_prompt_has_single_audio_slot(self):
        prompt = mw.build_asr_prompt_vllm(self.processor, "ctx", None)
        self.assertEqual(prompt.count("<|audio_pad|>"), 1)
        self.assertIn("<|audio_start|><|audio_pad|><|audio_end|>", prompt)
        self.assertIn("ctx", prompt)

    def test_force_language_suffix(self):
        for mode in ("repo", "vllm"):
            prompt = mw.build_asr_prompt(self.processor, "", "Chinese", mode=mode)
            self.assertTrue(prompt.endswith("language Chinese<asr_text>"))

    def test_build_asr_prompts_modes(self):
        primary, alt = mw.build_asr_prompts(self.processor, "c", None, mode="auto")
        self.assertIsNotNone(alt)
        self.assertNotEqual(primary, alt)
        self.assertEqual(primary.count("<|audio_pad|>"), 1)
        self.assertEqual(alt.count("<|audio_pad|>"), 1)

        primary_repo, alt_repo = mw.build_asr_prompts(self.processor, "c", None, mode="repo")
        self.assertIsNone(alt_repo)
        self.assertEqual(primary_repo, primary)

        primary_vllm, alt_vllm = mw.build_asr_prompts(self.processor, "c", None, mode="vllm")
        self.assertIsNone(alt_vllm)
        self.assertEqual(primary_vllm, alt)

    def test_validate_audio_slots_rejects_wrong_count(self):
        with self.assertRaises(mw.AsrPromptError):
            mw.validate_audio_slots("no audio here", self.processor, expected=1)
        with self.assertRaises(mw.AsrPromptError):
            mw.validate_audio_slots("<|audio_pad|><|audio_pad|>", self.processor, expected=1)

    def test_audio_slot_tokens_fallback_defaults(self):
        audio_token, bos, eos = mw.audio_slot_tokens(object())
        self.assertEqual(audio_token, "<|audio_pad|>")
        self.assertEqual(bos, "<|audio_start|>")
        self.assertEqual(eos, "<|audio_end|>")


class AudioPayloadTest(unittest.TestCase):
    def test_1d_float32_passthrough(self):
        wav = np.linspace(-1, 1, 1600, dtype=np.float64)
        out = mw.normalize_audio_payload(wav)
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(out.ndim, 1)
        self.assertEqual(out.shape[0], 1600)

    def test_2d_is_downmixed(self):
        wav = np.ones((2, 800), dtype=np.float32)
        out = mw.normalize_audio_payload(wav)
        self.assertEqual(out.ndim, 1)
        self.assertEqual(out.shape[0], 800)

    def test_list_input_supported(self):
        out = mw.normalize_audio_payload([0.0, 0.5, -0.5])
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(out.shape[0], 3)

    def test_empty_rejected(self):
        with self.assertRaises(ValueError):
            mw.normalize_audio_payload(np.zeros((0,), dtype=np.float32))


class _FakeEngine:
    def __init__(self, fail_first=False, fail_all=False):
        self.calls = []
        self._fail_first = fail_first
        self._fail_all = fail_all

    def generate(self, prompt_dict, sampling_params, request_id):
        self.calls.append(prompt_dict)
        if self._fail_all or (self._fail_first and len(self.calls) == 1):
            raise RuntimeError("placeholder / multimodal mismatch")

        async def _gen():
            return types.SimpleNamespace(outputs=[types.SimpleNamespace(text="ok")])

        return _gen()


def _fake_ext(engine, processor):
    return types.SimpleNamespace(
        engine_client=engine,
        processor=processor,
        max_asr_tokens=512,
        asr_prompt_mode="auto",
    )


def _vllm_module():
    module = types.ModuleType("vllm")

    class _SamplingParams:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    module.SamplingParams = _SamplingParams
    return module


class EngineGenerateTest(unittest.TestCase):
    def setUp(self):
        self.processor = _FakeProcessor()
        self.wav = np.zeros(1600, dtype=np.float32)

    def _run(self, ext, prompt, alt=None):
        with mock.patch.dict(sys.modules, {"vllm": _vllm_module()}):
            return asyncio.run(mw.engine_generate(ext, prompt, self.wav, alt))

    def test_success_on_primary_prompt(self):
        engine = _FakeEngine()
        ext = _fake_ext(engine, self.processor)
        prompt = mw.build_asr_prompt(self.processor, "", None, mode="repo")
        self.assertEqual(self._run(ext, prompt), "ok")
        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(engine.calls[0]["multi_modal_data"]["audio"][0].dtype, np.float32)

    def test_fallback_prompt_retried_once(self):
        engine = _FakeEngine(fail_first=True)
        ext = _fake_ext(engine, self.processor)
        primary, alt = mw.build_asr_prompts(self.processor, "", None, mode="auto")
        self.assertEqual(self._run(ext, primary, alt), "ok")
        self.assertEqual(len(engine.calls), 2, "主 prompt 失败后应回退重试一次")
        self.assertEqual(engine.calls[1]["prompt"], alt)

    def test_all_attempts_fail_raises_readable_error(self):
        engine = _FakeEngine(fail_all=True)
        ext = _fake_ext(engine, self.processor)
        primary, alt = mw.build_asr_prompts(self.processor, "", None, mode="auto")
        with self.assertRaises(mw.AsrEngineError) as ctx:
            self._run(ext, primary, alt)
        self.assertIn("--asr-prompt-mode", str(ctx.exception))

    def test_bad_placeholder_triggers_fallback(self):
        engine = _FakeEngine()
        ext = _fake_ext(engine, self.processor)
        alt = mw.build_asr_prompt_vllm(self.processor, "", None)
        # 主 prompt 缺占位符 → 校验失败 → 回退 alt（不消耗 engine 调用）
        self.assertEqual(self._run(ext, "no placeholder here", alt), "ok")
        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(engine.calls[0]["prompt"], alt)


if __name__ == "__main__":
    unittest.main()
