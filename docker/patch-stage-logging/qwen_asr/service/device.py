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
"""设备/厂商与运行时 profile 抽象（Ascend 优先，CUDA/CPU 可导入）。

职责：

- 设备名归一：``"auto"`` / ``"npu"`` / ``"npu:0"`` / ``"cuda:1"`` / ``"cpu"``；
- 厂商探测：``npu``（torch_npu 注册）> ``cuda`` > ``cpu``；
- 显存查询 / 缓存回收按厂商分派（``torch.npu.mem_get_info`` /
  ``torch.cuda.mem_get_info`` / ``torch.npu.empty_cache`` / ``torch.cuda.empty_cache``）；
- 运行时 profile（310P / 910B / generic）：分块长度、``max_tokens``、对齐器 dtype、
  ``max_model_len`` 与 ``max_num_batched_tokens`` 的默认值。

约束：

- **torch 延迟 import**：本模块在无 torch 环境下必须可导入、可单测
  （``examples`` 自测与 CI 静态检查依赖这一点）；
- 纯函数 + 无副作用：除显存查询/缓存回收外不做任何全局状态修改；
- 查询失败一律返回 ``None``（调用方按"保守等待"处理），不向上抛异常。
"""

import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

__all__ = [
    "VENDOR_NPU",
    "VENDOR_CUDA",
    "VENDOR_CPU",
    "DeviceProfile",
    "PROFILES",
    "PROFILE_310P",
    "PROFILE_910B",
    "PROFILE_GENERIC",
    "npu_available",
    "cuda_available",
    "torch_npu_importable",
    "detect_vendor",
    "primary_device",
    "normalize_device",
    "device_vendor",
    "device_index",
    "mem_get_info",
    "empty_cache",
    "detect_device_profile_name",
    "detection_report",
    "resolve_profile",
    "profile_by_name",
    "self_test",
]

logger = logging.getLogger(__name__)

VENDOR_NPU = "npu"
VENDOR_CUDA = "cuda"
VENDOR_CPU = "cpu"


# ---------------------------------------------------------------------------
# torch 延迟加载与厂商探测
# ---------------------------------------------------------------------------


def _torch() -> Optional[Any]:
    """返回 torch 模块；未安装/导入失败时返回 ``None``（便于单测替换）。"""
    try:
        import torch  # 延迟 import：无 torch 环境仍可导入本模块

        return torch
    except Exception:  # pragma: no cover - 仅缺依赖环境触发
        return None


def torch_npu_importable() -> bool:
    """``import torch_npu`` 是否成功（注册 ``npu`` device type 与 ``torch.npu``）。

    与 :func:`npu_available` 的区别：后者还要求驱动/设备就绪。serve 阶段可能
    早于 vLLM 平台插件导入 torch_npu，因此探测前先 best-effort 导入一次。
    """
    try:
        import torch_npu  # noqa: F401  # 仅需注册 device type

        return True
    except Exception:
        return False


def npu_available() -> bool:
    """torch_npu 是否可用（``torch.npu.is_available()`` 为真）。

    先 best-effort ``import torch_npu``：平台插件尚未加载时 ``torch.npu`` 还不存在，
    直接判断会把昇腾环境静默识别成 cpu/generic。
    """
    torch = _torch()
    if torch is None:
        return False
    if getattr(torch, "npu", None) is None:
        torch_npu_importable()
    npu = getattr(torch, "npu", None)
    if npu is None:
        return False
    try:
        return bool(npu.is_available())
    except Exception:  # pragma: no cover - 驱动异常时保守返回 False
        return False


def cuda_available() -> bool:
    """CUDA 是否可用（用于非昇腾分支的兼容与单测）。"""
    torch = _torch()
    cuda = getattr(torch, "cuda", None) if torch is not None else None
    if cuda is None:
        return False
    try:
        return bool(cuda.is_available())
    except Exception:  # pragma: no cover
        return False


def detect_vendor() -> str:
    """检测加速器厂商：``npu`` > ``cuda`` > ``cpu``。"""
    if npu_available():
        return VENDOR_NPU
    if cuda_available():
        return VENDOR_CUDA
    return VENDOR_CPU


def primary_device() -> str:
    """vLLM 主设备（与 vLLM 进程内设备索引一致）：``npu:0`` / ``cuda:0`` / ``cpu``。"""
    vendor = detect_vendor()
    if vendor == VENDOR_CPU:
        return VENDOR_CPU
    return f"{vendor}:0"


# ---------------------------------------------------------------------------
# 设备名归一与解析
# ---------------------------------------------------------------------------


def _parse_index(text: str) -> Optional[int]:
    """解析 ``vendor:N`` 的序号；无序号/非法返回 ``None``。"""
    if ":" not in text:
        return None
    suffix = text.split(":", 1)[1].strip()
    try:
        return int(suffix)
    except ValueError:
        return None


def normalize_device(name: Optional[str], default: Optional[str] = None) -> str:
    """归一设备名。

    接受 ``None`` / ``""`` / ``"auto"`` / ``"npu"`` / ``"npu:0"`` / ``"cuda:1"``
    / ``"cpu"``：

    - ``None`` / ``""`` / ``"auto"`` → ``default``（缺省为 :func:`primary_device`）；
    - ``"npu"`` / ``"cuda"`` → 补全序号 ``:0``；
    - 已知 ``vendor:N`` → 去空白小写原样返回；
    - 其它字符串 → 去空白小写原样返回（保持历史宽松语义，未知设备由调用方判定）。
    """
    if name is None or not str(name).strip() or str(name).strip().lower() == "auto":
        return default or primary_device()
    text = str(name).strip().lower()
    if text in (VENDOR_NPU, VENDOR_CUDA):
        return f"{text}:0"
    return text


def device_vendor(name: Optional[str]) -> str:
    """返回设备厂商（``npu`` / ``cuda`` / ``cpu``）；未知前缀返回原前缀。"""
    text = normalize_device(name)
    if text == VENDOR_CPU:
        return VENDOR_CPU
    return text.split(":", 1)[0]


def device_index(name: Optional[str]) -> Optional[int]:
    """返回加速器序号；``cpu`` / 未知设备 / 无法解析序号时返回 ``None``。"""
    text = normalize_device(name)
    vendor = text.split(":", 1)[0]
    if vendor not in (VENDOR_NPU, VENDOR_CUDA):
        return None
    return _parse_index(text)


# ---------------------------------------------------------------------------
# 显存查询与缓存回收
# ---------------------------------------------------------------------------


def mem_get_info(name: Optional[str]) -> Optional[Tuple[int, int]]:
    """返回 ``(free_bytes, total_bytes)``；cpu/查询失败返回 ``None``（不抛异常）。"""
    vendor = device_vendor(name)
    index = device_index(name)
    if index is None:
        return None
    torch = _torch()
    target = getattr(torch, vendor, None) if torch is not None else None
    if target is None or not hasattr(target, "mem_get_info"):
        return None
    try:
        free_bytes, total_bytes = target.mem_get_info(index)
        return int(free_bytes), int(total_bytes)
    except Exception:  # pragma: no cover - 驱动/未初始化时保守返回 None
        logger.debug("%s 显存查询失败（index=%s）", vendor, index, exc_info=True)
        return None


def empty_cache(devices: Optional[Iterable[str]] = None) -> None:
    """归还缓存分配器空闲块；``devices`` 为空时只清当前设备。

    ``torch_npu.empty_cache()`` 不接受设备参数（与 ``torch.cuda`` 一致），多设备
    场景（如 vLLM 在 npu:0、对齐器在 npu:1）需要临时切到目标设备清理再恢复，
    否则 npu:1 的缓存块不会归还驱动，调度器按空闲显存判断时会把后续任务误判
    为"显存不足"。清理失败不影响主流程。
    """
    vendor = detect_vendor()
    if vendor == VENDOR_CPU:
        return
    torch = _torch()
    target = getattr(torch, vendor, None) if torch is not None else None
    empty = getattr(target, "empty_cache", None) if target is not None else None
    if not callable(empty):
        return

    indices: List[int] = []
    for name in devices or ():
        if device_vendor(name) != vendor:
            continue
        index = device_index(name)
        if index is not None and index not in indices:
            indices.append(index)

    if not indices:
        try:
            empty()
        except Exception:  # pragma: no cover - 释放失败不影响主流程
            logger.debug("%s.empty_cache 失败", vendor, exc_info=True)
        return

    try:
        original = target.current_device() if hasattr(target, "current_device") else None
    except Exception:  # pragma: no cover - 驱动异常时按临时切换处理
        original = None
    for index in indices:
        try:
            if hasattr(target, "set_device"):
                target.set_device(index)
            empty()
        except Exception:  # pragma: no cover - 释放失败不影响主流程
            logger.debug("%s.empty_cache 失败（index=%s）", vendor, index, exc_info=True)
    if original is not None:
        try:
            target.set_device(original)
        except Exception:  # pragma: no cover - 恢复失败不影响主流程
            logger.debug("%s.set_device 恢复失败（index=%s）", vendor, original, exc_info=True)


# ---------------------------------------------------------------------------
# 运行时 profile
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DeviceProfile:
    """单卡运行时预算（分块/上下文/token/dtype）。

    Attributes:
        name: 档位名（``310p`` / ``910b`` / ``generic``）。
        asr_chunk_seconds: 单块 ASR 输入上限（秒）。
        align_chunk_seconds: 单块强制对齐输入上限（秒）。
        max_asr_tokens: ``SamplingParams.max_tokens``（ASR 输出额度）。
        aligner_dtype: 对齐器加载 dtype（``float16`` / ``bfloat16`` / ``auto``）。
        max_model_len: 建议注入 vLLM 的 ``--max-model-len``。
        max_num_batched_tokens: 建议注入的 ``--max-num-batched-tokens``。
        vllm_dtype: 建议注入的 ``--dtype``；``None`` 表示不注入（交给 vLLM auto）。
    """

    name: str
    asr_chunk_seconds: int
    align_chunk_seconds: int
    max_asr_tokens: int
    aligner_dtype: str
    max_model_len: int
    max_num_batched_tokens: int
    vllm_dtype: Optional[str] = None


#: Atlas 300I Duo（310P）：FP16、单 die 48GB、官方上下文上限 4096。
PROFILE_310P = DeviceProfile(
    name="310p",
    asr_chunk_seconds=120,
    align_chunk_seconds=120,
    max_asr_tokens=512,
    aligner_dtype="float16",
    max_model_len=4096,
    max_num_batched_tokens=4096,
    vllm_dtype="float16",
)

#: Ascend 910B（A2）：BF16、64GB。
PROFILE_910B = DeviceProfile(
    name="910b",
    asr_chunk_seconds=180,
    align_chunk_seconds=180,
    max_asr_tokens=4096,
    aligner_dtype="bfloat16",
    max_model_len=8192,
    max_num_batched_tokens=8192,
    vllm_dtype=None,
)

#: 未知/非昇腾设备的保守档：按 310P 分块与上下文，dtype 交给自动探测。
PROFILE_GENERIC = DeviceProfile(
    name="generic",
    asr_chunk_seconds=120,
    align_chunk_seconds=120,
    max_asr_tokens=2048,
    aligner_dtype="auto",
    max_model_len=4096,
    max_num_batched_tokens=4096,
    vllm_dtype=None,
)

PROFILES = {
    "310p": PROFILE_310P,
    "910b": PROFILE_910B,
    "generic": PROFILE_GENERIC,
}


def profile_by_name(name: str) -> DeviceProfile:
    """按档位名取 profile；未知档位抛 ``ValueError``（启动期快速失败）。"""
    key = str(name).strip().lower()
    if key not in PROFILES:
        raise ValueError(
            f"未知设备档位: {name!r}，可选值: {', '.join(PROFILES)}"
        )
    return PROFILES[key]


def _npu_device_name(index: int = 0) -> str:
    """返回 NPU 设备名（如 ``Ascend910B`` / ``Ascend310P``）；不可用返回空串。"""
    torch = _torch()
    npu = getattr(torch, "npu", None) if torch is not None else None
    get_name = getattr(npu, "get_device_name", None) if npu is not None else None
    if not callable(get_name):
        return ""
    try:
        return str(get_name(index))
    except Exception:  # pragma: no cover - 驱动异常时回退 generic
        return ""


def detect_device_profile_name() -> str:
    """自动识别档位：NPU 设备名含 ``310`` → 310p，含 ``910`` → 910b，否则 generic。"""
    if not npu_available():
        return "generic"
    name = _npu_device_name().lower()
    if "310" in name:
        return "310p"
    if "910" in name:
        return "910b"
    logger.warning(
        "无法从 NPU 设备名 %r 识别档位，回退 generic（分块 120s / max_model_len 4096）；"
        "可用 --device-profile 310p|910b 显式指定",
        name or "<empty>",
    )
    return "generic"


def detection_report() -> Dict[str, Any]:
    """设备探测报告（启动日志与排障用）。

    Returns:
        含 torch 版本、torch_npu 可导入性、npu/cuda 可用性、厂商、主设备、
        NPU 设备名、自动档位与 ``ASCEND_VISIBLE_DEVICES`` 的字典。
    """
    torch = _torch()
    torch_npu_ok = torch_npu_importable() if torch is not None else False
    vendor = detect_vendor()
    return {
        "torch": getattr(torch, "__version__", None) if torch is not None else None,
        "torchNpuImportable": bool(torch_npu_ok),
        "npuAvailable": npu_available(),
        "cudaAvailable": cuda_available(),
        "vendor": vendor,
        "primaryDevice": primary_device(),
        "npuDeviceName": _npu_device_name() if vendor == VENDOR_NPU else "",
        "profile": detect_device_profile_name(),
        "ascendVisibleDevices": os.environ.get("ASCEND_VISIBLE_DEVICES", ""),
    }


def resolve_profile(spec: Optional[str], device: Optional[str] = None) -> DeviceProfile:
    """解析 ``--device-profile``：``auto`` 按设备名识别，其余按显式档位。"""
    text = str(spec or "auto").strip().lower()
    if text in ("", "auto"):
        profile = profile_by_name(detect_device_profile_name())
    else:
        profile = profile_by_name(text)
    # device 参数当前只用于日志与未来按设备覆盖；保留签名避免调用方分支
    if device:
        logger.debug("设备 %s 使用档位 %s", device, profile.name)
    return profile


# ---------------------------------------------------------------------------
# 自测（无 torch 环境可运行；fake torch 由测试注入）
# ---------------------------------------------------------------------------


def self_test() -> None:
    """内置断言自测：任一断言失败即抛异常，全部通过打印 ``device self_test ok``。"""
    assert profile_by_name("310p") is PROFILE_310P
    assert profile_by_name("910B") is PROFILE_910B
    assert profile_by_name("generic") is PROFILE_GENERIC
    try:
        profile_by_name("310")
    except ValueError as exc:
        assert "310p" in str(exc)
    else:
        raise AssertionError("未知档位应抛 ValueError")

    assert PROFILE_310P.asr_chunk_seconds == 120
    assert PROFILE_310P.max_model_len == 4096
    assert PROFILE_310P.max_asr_tokens == 512
    assert PROFILE_310P.aligner_dtype == "float16"
    assert PROFILE_910B.asr_chunk_seconds == 180
    assert PROFILE_910B.max_model_len == 8192
    assert PROFILE_910B.aligner_dtype == "bfloat16"
    # 310P 的 max_tokens 必须明显小于上下文，避免 prompt+output 超限
    assert PROFILE_310P.max_asr_tokens < PROFILE_310P.max_model_len // 4

    # 设备名归一（不依赖真实 torch：primary_device 在无 torch 下为 cpu）
    assert normalize_device("cpu") == "cpu"
    assert normalize_device("NPU") == "npu:0"
    assert normalize_device(" npu:1 ") == "npu:1"
    assert normalize_device("cuda") == "cuda:0"
    assert normalize_device("cuda:2", default="cpu") == "cuda:2"
    assert normalize_device(None, default="cpu") == "cpu"
    assert normalize_device("auto", default="cpu") == "cpu"

    assert device_vendor("npu:1") == "npu"
    assert device_vendor("cuda:0") == "cuda"
    assert device_vendor("cpu") == "cpu"
    assert device_index("npu:0") == 0
    assert device_index("cuda:3") == 3
    assert device_index("cpu") is None
    assert device_index("npu:x") is None

    # mem_get_info / empty_cache 在无 torch 环境必须静默返回 None / 不抛异常
    assert mem_get_info("cpu") is None
    empty_cache()

    # 探测报告：无 torch 环境也必须可生成且字段齐全
    report = detection_report()
    for key in (
        "torch",
        "torchNpuImportable",
        "npuAvailable",
        "cudaAvailable",
        "vendor",
        "primaryDevice",
        "npuDeviceName",
        "profile",
        "ascendVisibleDevices",
    ):
        assert key in report, key
    assert report["vendor"] in (VENDOR_NPU, VENDOR_CUDA, VENDOR_CPU)
    assert isinstance(report["torchNpuImportable"], bool)

    print("device self_test ok")
