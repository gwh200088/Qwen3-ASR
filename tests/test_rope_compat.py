"""RoPE 在 transformers 4.x / 5.x 下的兼容性测试。

背景：transformers 5.x 起 ``ROPE_INIT_FUNCTIONS`` 只保留带 scaling 的类型
（linear/dynamic/yarn/longrope/llama3/proportional），**删除了 ``"default"``**，
旧实现 ``ROPE_INIT_FUNCTIONS[self.rope_type]`` 会在加载 Qwen3-ForcedAligner 时抛
``KeyError: 'default'``。本测试模拟 5.x 的注册表（无 default 键）验证回退实现。
"""

import types
import unittest
from unittest import mock

import torch

from qwen_asr.core.transformers_backend import modeling_qwen3_asr as modeling


def _fake_config(**overrides):
    """构造 RotaryEmbedding 所需的最小配置（5.x 用 rope_parameters）。"""
    base = dict(
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "mrope_section": [24, 20, 20],
        },
        max_position_embeddings=4096,
        head_dim=128,
        hidden_size=2048,
        num_attention_heads=16,
        # 4.x 的 default 实现读 config.rope_theta 属性，这里一并提供
        rope_theta=10000.0,
    )
    base.update(overrides)
    return types.SimpleNamespace(**base)


class RopeCompatTest(unittest.TestCase):
    def test_default_falls_back_when_registry_lacks_default(self):
        """模拟 5.x：注册表无 "default" 时走本地实现，结果与手算一致。"""
        config = _fake_config()
        registry = {k: v for k, v in modeling.ROPE_INIT_FUNCTIONS.items() if k != "default"}
        with mock.patch.object(modeling, "ROPE_INIT_FUNCTIONS", registry):
            emb = modeling.Qwen3ASRThinkerTextRotaryEmbedding(config)

        self.assertEqual(float(emb.attention_scaling), 1.0)
        self.assertEqual(tuple(emb.mrope_section), (24, 20, 20))
        self.assertTrue(torch.isfinite(emb.inv_freq).all())
        self.assertEqual(tuple(emb.inv_freq.shape), (64,))  # head_dim / 2

        expected = 1.0 / (10000.0 ** (torch.arange(0, 128, 2).float() / 128))
        self.assertTrue(torch.allclose(emb.inv_freq.cpu(), expected, rtol=1e-6, atol=0))

    def test_default_uses_registry_when_available(self):
        """4.x：注册表自带 default 时仍走 transformers 实现（不被兼容层覆盖）。"""
        if "default" not in modeling.ROPE_INIT_FUNCTIONS:
            self.skipTest("当前 transformers 版本没有 default 键（5.x 环境）")
        emb = modeling.Qwen3ASRThinkerTextRotaryEmbedding(_fake_config())
        self.assertEqual(float(emb.attention_scaling), 1.0)
        self.assertTrue(torch.isfinite(emb.inv_freq).all())

    def test_unknown_rope_type_falls_back_instead_of_crashing(self):
        """未知 rope_type 不应让模型加载直接失败。"""
        config = _fake_config(
            rope_parameters={"rope_type": "not-a-real-type", "rope_theta": 10000.0}
        )
        emb = modeling.Qwen3ASRThinkerTextRotaryEmbedding(config)
        self.assertTrue(torch.isfinite(emb.inv_freq).all())
        self.assertEqual(tuple(emb.mrope_section), (24, 20, 20))

    def test_causal_mask_embeds_arg_matches_installed_transformers(self):
        """4.x 用 input_embeds，5.5+ 用 inputs_embeds；探测值必须与签名一致。"""
        import inspect

        from transformers.masking_utils import create_causal_mask

        params = inspect.signature(create_causal_mask).parameters
        self.assertIn(modeling._CAUSAL_MASK_EMBEDS_ARG, params)

    def test_rope_scaling_legacy_attribute_is_supported(self):
        """4.x 风格：只有 rope_scaling 属性、没有 rope_parameters。"""
        config = types.SimpleNamespace(
            rope_scaling={
                "rope_type": "default",
                "rope_theta": 10000.0,
                "mrope_section": [24, 20, 20],
            },
            max_position_embeddings=4096,
            head_dim=128,
            hidden_size=2048,
            num_attention_heads=16,
            rope_theta=10000.0,
        )
        emb = modeling.Qwen3ASRThinkerTextRotaryEmbedding(config)
        self.assertTrue(torch.isfinite(emb.inv_freq).all())


if __name__ == "__main__":
    unittest.main()
