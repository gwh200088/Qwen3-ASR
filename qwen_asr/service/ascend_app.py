# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""vLLM 0.23 公开 ``--middleware`` 的扩展入口（Ascend 分支）。

vLLM 0.23 的 ``build_app`` 支持 ``--middleware <import.path>``：类会被
``app.add_middleware(cls)`` 实例化（只传 ``app``，不能传构造参数），函数会被
``@app.middleware("http")`` 挂载。本模块用类入口完成三件事：

1. **构造期加载扩展**：从环境变量 ``QWEN_ASR_EXT_CONFIG`` 读取
   ``serve.py`` 写入的扩展参数，调用 ``load_extensions``（对齐器/说话人/
   scheduler/启动显存校验）；失败即抛异常终止启动（快速失败）。
2. **请求期委托**：``POST /v1/audio/transcriptions`` 交给
   ``TranscriptionsMiddleware``；engine_client 在首次请求时从
   ``scope["app"].state.engine_client`` 懒解析并缓存（vLLM ``init_app_state``
   在 app 构建完成后写入）。
3. **健康检查**：``GET /health/detail`` 直接返回调度状态 + 设备档位字段，
   不再依赖在 app 上注册路由。

不再 monkey-patch ``vllm.entrypoints.openai.api_server``：只依赖 0.23 的公开
``--middleware`` 机制，API 小版本漂移时影响面可控。
"""

import json
import logging
import os
from types import SimpleNamespace
from typing import Any, Dict, Optional

from .device import detection_report, device_vendor, primary_device, resolve_profile
from .extensions import ExtensionState, diarizer_npu_ops_state, load_extensions
from .middleware import TranscriptionsMiddleware, _send_json

__all__ = ["EXT_CONFIG_ENV", "QwenAsrMiddleware", "load_extension_config"]

logger = logging.getLogger(__name__)

#: 服务日志格式（与 vLLM 的 vllm logger 并列输出）
_PACKAGE_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def _ensure_package_logging() -> None:
    """给 ``qwen_asr`` 包挂独立 handler，避免 INFO 被 vLLM 的日志配置吞掉。

    vLLM 0.23 的 ``dictConfig`` 只配置 ``vllm`` logger（``propagate=False``），
    **不配置 root**；因此 ``qwen_asr.*`` 的 INFO 会落到未配置的 root 上被丢弃
    （此前真机日志里看不到 ``QwenAsrMiddleware 就绪``/阶段耗时）。
    这里在包级挂一个 stderr handler 并显式设置级别，且停止向 root 传播：

    - 级别由 ``QWEN_ASR_LOG_LEVEL`` 控制（默认 ``INFO``，排障可设 ``DEBUG``）；
    - 幂等：重复 import 不会叠加 handler。
    """
    package = logging.getLogger("qwen_asr")
    if getattr(package, "_qwen_asr_handler", None) is not None:
        return
    level_name = os.environ.get("QWEN_ASR_LOG_LEVEL", "INFO").strip().upper()
    package.setLevel(getattr(logging, level_name, logging.INFO))
    handler = logging.StreamHandler()
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(logging.Formatter(_PACKAGE_LOG_FORMAT))
    package.addHandler(handler)
    package.propagate = False
    package._qwen_asr_handler = handler


_ensure_package_logging()

#: serve.py 写入、middleware 构造期读取的扩展配置环境变量
EXT_CONFIG_ENV = "QWEN_ASR_EXT_CONFIG"


def load_extension_config() -> Dict[str, Any]:
    """读取并校验 ``QWEN_ASR_EXT_CONFIG``。

    Raises:
        RuntimeError: 环境变量缺失/JSON 非法/缺 model_path（启动期快速失败）。
    """
    raw = os.environ.get(EXT_CONFIG_ENV, "").strip()
    if not raw:
        raise RuntimeError(
            f"缺少扩展配置环境变量 {EXT_CONFIG_ENV}；请通过 qwen-asr-serve 启动"
            "（它会写入配置并追加 --middleware），不要直接调用 vllm serve。"
        )
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"{EXT_CONFIG_ENV} 不是合法 JSON（{exc}）；请通过 qwen-asr-serve 启动。"
        ) from exc
    if not isinstance(payload, dict) or not str(payload.get("model_path", "")).strip():
        raise RuntimeError(
            f"{EXT_CONFIG_ENV} 缺少 model_path；请通过 qwen-asr-serve <model_path> 启动。"
        )
    return payload


def _health_payload(ext: ExtensionState) -> Dict[str, Any]:
    """``/health/detail`` 响应体：调度状态 + 设备档位/分块配置。"""
    stats = ext.scheduler.stats() if ext.scheduler is not None else {}
    payload: Dict[str, Any] = {
        "status": "ok",
        "extensionModelsLoaded": ext.extensions_enabled,
        **stats,
        "deviceProfile": ext.device_profile,
        "deviceVendor": device_vendor(primary_device()),
        "asrChunkSeconds": ext.asr_chunk_seconds,
        "alignChunkSeconds": ext.align_chunk_seconds,
        "maxAsrTokens": ext.max_asr_tokens,
        "alignerDtype": ext.aligner_dtype,
        "alignerDevice": ext.aligner_device,
        "diarizerDevice": ext.diarizer_device,
        "diarizerNpuOps": ext.diarizer_npu_ops,
        "diarizerNpuOpsState": diarizer_npu_ops_state(ext),
        "maxModelLen": ext.max_model_len,
        "maxNumBatchedTokens": ext.max_num_batched_tokens,
    }
    return payload


class QwenAsrMiddleware:
    """vLLM ``--middleware`` 类入口：构造期加载扩展，请求期委托转录中间件。"""

    def __init__(self, app: Any) -> None:
        self.app = app
        config = load_extension_config()
        ext_args_dict = dict(config.get("ext_args") or {})
        # serve 阶段（早于 vLLM 平台初始化）的探测结果：仅用于比对告警，
        # 扩展设备/档位一律以本阶段（build_app 之后）的运行时探测为准
        for key in ("resolved_profile", "resolved_primary"):
            value = config.get(key)
            if value and not ext_args_dict.get(key):
                ext_args_dict[key] = value
        ext_args = SimpleNamespace(**ext_args_dict)
        model_path = str(config["model_path"])
        served_model_names = list(config.get("served_model_names") or [])

        profile = resolve_profile(
            getattr(ext_args, "device_profile", None), device=primary_device()
        )
        logger.info(
            "QwenAsrMiddleware 开始加载扩展：model=%s，档位=%s，主设备=%s；探测=%s",
            model_path,
            profile.name,
            primary_device(),
            detection_report(),
        )
        try:
            self.ext: ExtensionState = load_extensions(
                ext_args, model_path, served_model_names
            )
        except Exception as exc:
            raise RuntimeError(
                f"qwen-asr-serve 扩展模型加载/显存启动校验失败，服务终止启动: {exc}"
            ) from exc

        # 复用现有纯 ASGI 转录中间件；engine_client 在请求期懒解析
        self.transcriptions = TranscriptionsMiddleware(app, self.ext)
        logger.info(
            "QwenAsrMiddleware 就绪：TranscriptionsMiddleware 已接管 "
            "/v1/audio/transcriptions，/health/detail 由本中间件响应"
        )

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if (
            scope.get("type") == "http"
            and scope.get("method") == "GET"
            and scope.get("path") == "/health/detail"
        ):
            await _send_json(send, 200, _health_payload(self.ext))
            return
        await self.transcriptions(scope, receive, send)
