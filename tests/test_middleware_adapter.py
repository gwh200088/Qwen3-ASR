# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
"""vLLM --middleware 适配器实例化冒烟：构造期加载扩展 + /health/detail + 透传。

运行：``python -m unittest tests.test_middleware_adapter -v``
"""

import asyncio
import json
import os
import unittest
from unittest import mock

from qwen_asr.service import ascend_app
from qwen_asr.service.extensions import ExtensionState


class _FakeTranscriptions:
    """替代 TranscriptionsMiddleware：记录构造参数与调用。"""

    instances = []

    def __init__(self, app, ext):
        self.app = app
        self.ext = ext
        self.calls = []
        _FakeTranscriptions.instances.append(self)

    async def __call__(self, scope, receive, send):
        self.calls.append(scope)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"passthrough"})


class MiddlewareAdapterTest(unittest.TestCase):
    def setUp(self):
        _FakeTranscriptions.instances = []
        self._old_env = os.environ.get(ascend_app.EXT_CONFIG_ENV)

    def tearDown(self):
        if self._old_env is None:
            os.environ.pop(ascend_app.EXT_CONFIG_ENV, None)
        else:
            os.environ[ascend_app.EXT_CONFIG_ENV] = self._old_env

    def _set_env(self, payload):
        os.environ[ascend_app.EXT_CONFIG_ENV] = json.dumps(payload, ensure_ascii=False)

    def _build(self, ext=None, captured=None):
        self._set_env(
            {
                "ext_args": {"device_profile": "310p"},
                "model_path": "/models/Qwen3-ASR-1.7B",
                "served_model_names": ["qwen3-asr"],
                "resolved_profile": "310p",
                "resolved_primary": "npu:0",
            }
        )
        state = ext if ext is not None else ExtensionState()

        def _fake_load(ext_args, model_path, served_model_names):
            if captured is not None:
                captured.append(
                    {
                        "ext_args": ext_args,
                        "model_path": model_path,
                        "served_model_names": served_model_names,
                    }
                )
            return state

        with mock.patch.object(ascend_app, "load_extensions", side_effect=_fake_load), \
             mock.patch.object(ascend_app, "TranscriptionsMiddleware", _FakeTranscriptions):
            return ascend_app.QwenAsrMiddleware(app="fake-app")

    def test_missing_env_raises(self):
        os.environ.pop(ascend_app.EXT_CONFIG_ENV, None)
        with self.assertRaises(RuntimeError):
            ascend_app.load_extension_config()

    def test_env_without_model_path_raises(self):
        self._set_env({"ext_args": {}})
        with self.assertRaises(RuntimeError):
            ascend_app.load_extension_config()

    def test_init_injects_resolved_values_and_wraps_middleware(self):
        captured = []
        mw = self._build(captured=captured)
        self.assertEqual(mw.ext.__class__, ExtensionState)
        self.assertEqual(mw.transcriptions.app, "fake-app")
        self.assertIs(mw.transcriptions.ext, mw.ext)
        # resolved_* 注入到 ext_args（供 load_extensions 比对告警）
        self.assertEqual(len(captured), 1)
        ext_args = captured[0]["ext_args"]
        self.assertEqual(ext_args.device_profile, "310p")
        self.assertEqual(ext_args.resolved_profile, "310p")
        self.assertEqual(ext_args.resolved_primary, "npu:0")
        self.assertEqual(captured[0]["model_path"], "/models/Qwen3-ASR-1.7B")
        self.assertEqual(captured[0]["served_model_names"], ["qwen3-asr"])

    def test_health_detail_returns_200_json(self):
        mw = self._build()
        sent = []

        async def _send(message):
            sent.append(message)

        scope = {"type": "http", "method": "GET", "path": "/health/detail"}
        asyncio.run(mw(scope, None, _send))
        self.assertEqual(sent[0]["type"], "http.response.start")
        self.assertEqual(sent[0]["status"], 200)
        body = json.loads(sent[1]["body"].decode("utf-8"))
        for key in ("status", "extensionModelsLoaded", "deviceProfile", "deviceVendor"):
            self.assertIn(key, body)
        self.assertEqual(mw.transcriptions.calls, [], "健康检查不应进入转录中间件")

    def test_other_paths_delegate_to_transcriptions_middleware(self):
        mw = self._build()
        sent = []

        async def _send(message):
            sent.append(message)

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/v1/audio/transcriptions",
        }
        asyncio.run(mw(scope, None, _send))
        self.assertEqual(len(mw.transcriptions.calls), 1)
        self.assertEqual(sent[1]["body"], b"passthrough")


if __name__ == "__main__":
    unittest.main()
