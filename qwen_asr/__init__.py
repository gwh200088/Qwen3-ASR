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
"""qwen_asr: Qwen3-ASR package.

延迟导入（PEP 562）：包初始化只引 importlib.metadata，不在 import 时加载
torch/transformers/vllm。原因：``qwen-asr-serve`` 入口会先导入包再执行
``qwen_asr.cli.gpu_order.apply_early_gpu_order`` 重排 ``CUDA_VISIBLE_DEVICES``；
若此处提前 ``from .inference.qwen3_asr import ...``（会 import vllm），
CUDA 设备映射在重排前就被固化，导致主进程扩展模型落卡与 ``--asr-devices``
预期不一致。``from qwen_asr import Qwen3ASRModel`` 等仍按需触发导入。
"""

from importlib.metadata import version as _pkg_version

try:
    __version__ = _pkg_version("qwen-asr")
except Exception:
    # 未安装或包元数据不可用时回退占位版本，保证 from qwen_asr import * 不再 AttributeError
    __version__ = "0.0.0"

#: 名称 -> (相对模块, 属性)；首次访问时导入并缓存
_LAZY_EXPORTS = {
    "Qwen3ASRModel": (".inference.qwen3_asr", "Qwen3ASRModel"),
    "Qwen3ForcedAligner": (".inference.qwen3_forced_aligner", "Qwen3ForcedAligner"),
    "SpeakerDiarizer": (".inference.qwen3_speaker_diarizer", "SpeakerDiarizer"),
    "parse_asr_output": (".inference.utils", "parse_asr_output"),
}


def __getattr__(name: str):
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module_name, attr = target
    value = getattr(importlib.import_module(module_name, __name__), attr)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


__all__ = ["Qwen3ASRModel", "Qwen3ForcedAligner", "SpeakerDiarizer", "parse_asr_output", "__version__"]
