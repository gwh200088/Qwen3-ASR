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
"""
服务扩展状态与加载器（qwen-asr-serve 进程内扩展）。

职责（对应 spec「服务架构（vLLM 进程内扩展）」与「显存预算方案」）：

- `ExtensionState`：扩展运行态——aligner / diarizer / processor（CPU 常驻）/
  GpuScheduler / 进程级对齐锁 / 全部服务配置项 / engine_client 注入位；
- `load_extensions()`：启动时加载 processor 与两个扩展模型（未显式禁用时），
  设备搬移后构建调度器并执行**按设备最小瞬态需求**的启动快速失败校验；
- `should_inject_gmu()`：单卡默认拓扑下自动注入 `--gpu-memory-utilization 0.70`
  的判定（纯函数，serve.py 复用）。

重依赖（torch / transformers / pyannote）全部延迟 import：本模块顶层仅依赖
标准库与 scheduler，无 GPU 环境下可正常导入与单测。
"""

import logging
import os
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .device import (
    DeviceProfile,
    device_vendor,
    normalize_device,
    primary_device,
    resolve_profile,
)
from .scheduler import (
    GpuScheduler,
    estimate_task_need_mb,
)

__all__ = [
    "VLLM_PRIMARY_DEVICE",
    "vllm_primary_device",
    "resolve_extension_devices",
    "diarizer_npu_ops_state",
    "ExtensionState",
    "load_extensions",
    "should_inject_gmu",
    "budget_devices",
]

logger = logging.getLogger(__name__)


def vllm_primary_device() -> str:
    """vLLM 主设备（``npu:0`` / ``cuda:0`` / ``cpu``），按运行时厂商探测。"""
    return primary_device()


#: 兼容别名：导入时探测一次；运行期判定请用 :func:`vllm_primary_device`
VLLM_PRIMARY_DEVICE = vllm_primary_device()


def resolve_extension_devices(
    profile_name: str,
    aligner_device: Optional[str],
    diarizer_device: Optional[str],
    primary: str,
    npu_ops: str = "off",
) -> Tuple[str, str]:
    """解析对齐/说话人设备：未显式指定时跟随主设备，310P 上 diarizer 默认回退 CPU。

    310P 的 pyannote segmentation（SincNet + 4×BiLSTM）在 NPU 上会触发
    ``ACL stream synchronize failed, error code:507018``（AICPU exception，
    实测于 2026-12-09），因此 ``--diarizer-device`` 未显式指定时默认用 cpu 并告警；
    显式传 ``npu:*`` 仍按用户意图执行（便于验证 LSTM FP16 补丁）。

    ``npu_ops != "off"`` 表示用户显式要求说话人上卡：此时若未指定
    ``--diarizer-device``，直接使用主设备（不再走 310P→CPU 降级）。
    """
    explicit_aligner = str(aligner_device or "").strip()
    explicit_diarizer = str(diarizer_device or "").strip()
    aligner = normalize_device(explicit_aligner or primary)
    diarizer = normalize_device(explicit_diarizer or primary)
    npu_ops_value = str(npu_ops or "off").strip().lower()
    npu_ops_enabled = npu_ops_value != "off"
    if npu_ops_enabled and str(profile_name or "").strip().lower() == "310p":
        if npu_ops_value == "pyanet-fp16":
            logger.warning(
                "设备档位 310p 上 pyannote segmentation 的 LSTM 要求 FP32 输入"
                "（实测输入 FP16 会报 ValueError: input must have the type torch.float32），"
                "--diarizer-npu-ops=pyanet-fp16 仅适用于 910B；310P 应改用 "
                "--diarizer-npu-ops pyanet-fp32（实验性）或保持 off。"
            )
        else:
            logger.info(
                "设备档位 310p 启用 --diarizer-npu-ops=%s（实验性）：只搬 segmentation、"
                "LSTM 保持 FP32；算子覆盖与精度需真机实测，失败会自动回退 cpu。",
                npu_ops_value,
            )
    if npu_ops_enabled and not explicit_diarizer:
        logger.info(
            "已开启 --diarizer-npu-ops=%s 且未显式指定 --diarizer-device："
            "说话人识别使用主设备 %s（失败会自动回退 cpu）",
            npu_ops,
            diarizer,
        )
        return aligner, diarizer
    if (
        not explicit_diarizer
        and str(profile_name or "").strip().lower() == "310p"
        and device_vendor(diarizer) == "npu"
    ):
        logger.warning(
            "设备档位 310p 且未显式指定 --diarizer-device：pyannote 的 LSTM/掩码算子在 "
            "310P NPU 上会触发 ACL 507018（aicpu exception），已自动改用 cpu；"
            "如需上卡请显式传 --diarizer-device npu:0 并开启 --diarizer-npu-ops。"
        )
        diarizer = "cpu"
    return aligner, diarizer


def diarizer_npu_ops_state(state: "ExtensionState") -> str:
    """说话人 NPU 开关的**实时**状态（``off`` / ``active`` / ``fallback``）。

    ``ExtensionState.diarizer_npu_ops_state`` 是加载时快照；运行期上卡失败后
    ``SpeakerDiarizer._npu_ops_state`` 会变成 ``fallback``，此处优先读对象上的
    实时值，避免日志与 ``/health/detail`` 报错误的 ``active``。
    """
    live = getattr(getattr(state, "diarizer", None), "_npu_ops_state", None)
    if live:
        return str(live)
    return str(getattr(state, "diarizer_npu_ops_state", "off") or "off")


@dataclass
class ExtensionState:
    """服务扩展运行态（由 `load_extensions` 构造，serve 钩子注入 engine_client）。

    Attributes:
        aligner: Qwen3ForcedAligner 实例；显式禁用（--forced-aligner ""）时为 None。
        diarizer: SpeakerDiarizer 实例；显式禁用（--diarizer ""）时为 None。
        processor: Qwen3ASRProcessor（仅 tokenizer/特征提取器，CPU 常驻不占显存），
            供 middleware 构造 chat template prompt。
        scheduler: GPU 显存感知调度器（segment 模式准入与排队）。
        aligner_lock: 进程级锁，串行化 aligner 前向（transformers 模型无并发保证）。
        aligner_device / diarizer_device: 规范化设备串（normalize_device 后）。
        segment_gap_threshold / max_segment_seconds: segment 切分参数。
        speaker_attribution / speaker_merge_gap: 说话人归属模式（word 词级归属 /
            segment 段级投票）与 word 模式同人相邻段合并阈值（秒，<=0 不合并）。
        punctuation_split: 句末标点硬切分开关（True 恒切分 + 标点附前段末尾；
            False 纯间隙切分，segment_split_mode 被忽略）。
        segment_split_mode: 切分维度模式——punctuation（默认，只按句末标点 +
            段长兜底，静音间隙与句中说话人变化均不切分）或 hybrid（标点 +
            间隙 + 说话人变化，上一代行为）；仅 punctuation_split=True 生效，
            segment_gap_threshold 与 speaker_merge_gap 仅 hybrid 生效。
        period_split_rule: ASCII 句点规则——smart（默认：小数、常见缩写、点后
            紧跟字母的缩略/域名不切）或 legacy（任何句点都切）；仅
            punctuation_split=True 生效，--punctuation-split off 时被忽略。
        audio_chunk_boundary: 长音频分块边界检测——vad（默认，silero-vad 在
            目标切点附近找语音停顿，不可用时自动回退能量法）或 energy（最低
            能量点，上一代行为）。
        diarization_min_speakers / diarization_max_speakers: 说话人数约束的
            服务级默认（None 不约束）；请求级 min_speakers/max_speakers
            form 参数未传时回退到此默认，透传 pyannote 聚类约束。
        diarization_clustering_threshold: 说话人聚类阈值服务级覆写（None =
            管线默认，具体值以部署机模型 config.yaml 为准；调低更倾向拆分
            说话人，过度调低会过分割一人成多）。
        diarizer_embedding: diarization 声纹向量化模式——wespeaker（默认，
            community-1 管线现状）或 campplus（中文域 CAM++ 声纹 + 3.1 式
            AHC 余弦聚类，缓解中文男声相近被合并）。
        diarizer_embedding_model: CAM++ 声纹模型本地目录（campplus 模式
            必填；wespeaker 模式下传入被忽略并告警）。
        max_audio_seconds / max_audio_bytes: 音频时长（秒）与体积（字节）上限。
        align_batch_size: 对齐批大小（亦是标准模式 ASR 并发信号量上限）。
        aligner_attn: 对齐器注意力实现（sdpa 默认 / eager / auto=交给 config）。
        asr_prompt_mode: ASR prompt 模式（auto / repo / vllm，见 middleware）。
        scheduler_admission_timeout / scheduler_recheck_interval /
            scheduler_unknown_memory_grace: 调度器排队超时（秒）、周期重查间隔
            （秒）与未知显存降级阈值（连续失败次数）。
        align_mem_base_mb / align_mem_per_batch_mb / diar_mem_base_mb /
            diar_mem_per_sec_mb: 瞬态显存预估标定覆盖（缺省为 GPU 经验值）。
        served_model_names: 已加载模型名列表；空列表表示不做 model 名校验。
        vllm_primary_device: vLLM 主设备约定（运行时探测：npu:0 / cuda:0 / cpu）。
        engine_client: vLLM 引擎客户端（serve 钩子从 build_app 提取后注入）。
    """

    aligner: Optional[Any] = None
    diarizer: Optional[Any] = None
    processor: Optional[Any] = None
    scheduler: Optional[GpuScheduler] = None
    aligner_lock: threading.Lock = field(default_factory=threading.Lock)

    aligner_device: str = "cpu"
    diarizer_device: str = "cpu"
    diarizer_npu_ops: str = "off"
    diarizer_npu_ops_state: str = "off"
    device_profile: str = "generic"
    asr_chunk_seconds: int = 180
    align_chunk_seconds: int = 180
    max_asr_tokens: int = 4096
    aligner_dtype: str = "auto"
    aligner_attn: str = "sdpa"
    asr_prompt_mode: str = "auto"
    max_model_len: int = 8192
    max_num_batched_tokens: int = 8192
    scheduler_admission_timeout: float = 600.0
    scheduler_recheck_interval: float = 2.0
    scheduler_unknown_memory_grace: int = 3
    align_mem_base_mb: int = 512
    align_mem_per_batch_mb: int = 256
    diar_mem_base_mb: int = 256
    diar_mem_per_sec_mb: float = 0.0625
    segment_gap_threshold: float = 2.0
    max_segment_seconds: float = 30.0
    speaker_attribution: str = "word"
    speaker_merge_gap: float = 2.0
    punctuation_split: bool = True
    segment_split_mode: str = "punctuation"
    period_split_rule: str = "smart"
    audio_chunk_boundary: str = "vad"
    diarization_min_speakers: Optional[int] = None
    diarization_max_speakers: Optional[int] = None
    diarization_clustering_threshold: Optional[float] = None
    diarization_min_cluster_size: Optional[int] = None
    diarizer_embedding: str = "wespeaker"
    diarizer_embedding_model: Optional[str] = None
    max_audio_seconds: float = 3600.0
    max_audio_bytes: int = 500 * 1024 * 1024
    align_batch_size: int = 4
    served_model_names: List[str] = field(default_factory=list)
    vllm_primary_device: str = VLLM_PRIMARY_DEVICE
    engine_client: Optional[Any] = None

    @property
    def extensions_enabled(self) -> bool:
        """是否启用了任一扩展模型（aligner / diarizer）。"""
        return self.aligner is not None or self.diarizer is not None


def budget_devices(state: ExtensionState) -> Tuple[str, str]:
    """返回预算用的 (aligner 设备, diarizer 设备)。

    未启用的扩展以 "cpu" 屏蔽——cpu 设备不参与显存准入（见 scheduler
    `estimate_task_need_mb` / `device_index`），从而禁用侧不产生任何预算需求。
    """
    aligner_dev = state.aligner_device if state.aligner is not None else "cpu"
    diarizer_dev = state.diarizer_device if state.diarizer is not None else "cpu"
    return aligner_dev, diarizer_dev


def should_inject_gmu(
    aligner_dev: Optional[str],
    diarizer_dev: Optional[str],
    user_specified_gmu: bool,
    primary: Optional[str] = None,
) -> bool:
    """是否应自动注入 `--gpu-memory-utilization 0.70`（纯函数）。

    条件（spec「gpu_memory_utilization 自动调整」）：任一扩展启用且其设备归一后
    等于 vLLM 主设备（``npu:0`` / ``cuda:0``，同进程设备索引下自洽），且用户
    未显式指定该参数。本函数约定只在至少一个扩展启用时被调用；禁用侧设备
    传入 "cpu"（见 `budget_devices`），从而不参与判定。

    混合拓扑（如 aligner 在主设备、diarizer 在另一设备）同样命中 any() 注入：
    只要任一扩展与 vLLM 共享主设备，vLLM 预分配就必须为该扩展预留显存，
    与另一扩展所在设备无关。
    """
    if user_specified_gmu:
        return False
    target = normalize_device(primary or vllm_primary_device())
    devices = (normalize_device(aligner_dev), normalize_device(diarizer_dev))
    return any(d == target for d in devices)


def _device_roles(
    vllm_primary: str,
    aligner: Optional[Any],
    aligner_device: str,
    diarizer: Optional[Any],
    diarizer_device: str,
) -> Dict[str, str]:
    """构建 设备 -> 角色描述 表（供 /health/detail devices[].role 展示）。

    形如 {"npu:0": "vllm+aligner+diarizer", "npu:1": "diarizer"}。
    """
    roles: Dict[str, List[str]] = {}

    def _add(dev: str, part: str) -> None:
        name = normalize_device(dev)
        parts = roles.setdefault(name, [])
        if part not in parts:
            parts.append(part)

    _add(vllm_primary, "vllm")
    if aligner is not None:
        _add(aligner_device, "aligner")
    if diarizer is not None:
        _add(diarizer_device, "diarizer")
    return {dev: "+".join(parts) for dev, parts in roles.items()}


def _move_to_device(model: Any, device: str) -> None:
    """将已加载模型搬移到指定设备；cpu 或无 to() 能力时不动作。"""
    if not device or device == "cpu":
        return
    to_fn = getattr(model, "to", None)
    if callable(to_fn):
        to_fn(device)


def _load_aligner(name: str, device: str, dtype: str = "auto", attn: str = "sdpa") -> Any:
    """加载强制对齐模型（device_map 优先，失败回退手动搬移；两条路径都保留 dtype/attn）。

    - ``attn``：显式注意力实现（``sdpa`` / ``eager`` / ``auto``）。默认 ``sdpa``，
      避免 checkpoint config 预置 ``flash_attention_2`` 时在 NPU 上加载/前向直接失败；
    - ``dtype``：由设备档位决定（310P 必须 ``float16``、910B ``bfloat16``）；
      **cpu 设备强制 ``float32``**（bf16/fp16 在 CPU 上不稳且无收益）；
    - 回退路径（``device_map="npu:N"`` 不被 accelerate/torch_npu 接受时）保留
      ``dtype`` 与 ``attn_implementation``，不再退化成 fp32；
    - 加载后打印实测 device/dtype（``next(model.parameters())``），便于真机核对。
    """
    from ..inference.qwen3_forced_aligner import Qwen3ForcedAligner

    dtype_name = str(dtype or "auto").strip().lower()
    attn_name = str(attn or "sdpa").strip().lower()
    if attn_name not in ("auto", "sdpa", "eager"):
        raise ValueError(
            f"未知的对齐器注意力实现: {attn!r}；可选 auto / sdpa / eager"
        )

    load_kwargs: Dict[str, Any] = {}
    torch = None
    try:
        import torch as _torch

        torch = _torch
    except Exception:  # pragma: no cover - torch 缺失时交由上层报错
        torch = None

    if dtype_name == "auto":
        dtype_name = "bfloat16"  # 历史行为：auto 时尝试 bfloat16
    if str(device).strip().lower() == "cpu" and dtype_name in ("bfloat16", "float16"):
        logger.warning(
            "对齐器设备为 cpu：dtype %s 改为 float32（CPU 上 bf16/fp16 不稳且无收益）",
            dtype_name,
        )
        dtype_name = "float32"
    if torch is not None:
        torch_dtype = getattr(torch, dtype_name, None)
        if torch_dtype is None:
            raise ValueError(
                f"未知的对齐器 dtype: {dtype!r}；可选 auto / float16 / bfloat16 / float32"
            )
        load_kwargs["dtype"] = torch_dtype
    if attn_name != "auto":
        load_kwargs["attn_implementation"] = attn_name

    try:
        aligner = Qwen3ForcedAligner.from_pretrained(name, device_map=device, **load_kwargs)
        load_path = "device_map"
    except Exception as first_error:
        logger.warning(
            "对齐模型按 device_map=%s + dtype=%s + attn=%s 加载失败（%s），"
            "回退默认加载后手动搬移到 %s（保留 dtype/attn）",
            device,
            dtype_name,
            attn_name,
            first_error,
            device,
        )
        aligner = Qwen3ForcedAligner.from_pretrained(name, **load_kwargs)
        _move_to_device(aligner.model, device)
        load_path = "manual_to"

    _log_aligner_runtime(aligner, name, device, dtype_name, attn_name, load_path)
    return aligner


def _log_aligner_runtime(
    aligner: Any,
    name: str,
    device: str,
    dtype_name: str,
    attn_name: str,
    load_path: str,
) -> None:
    """打印对齐器实测 device/dtype（真机核对用；取不到参数时记 unknown）。"""
    real_device: Any = "unknown"
    real_dtype: Any = "unknown"
    try:
        param = next(aligner.model.parameters())
        real_device = param.device
        real_dtype = param.dtype
    except Exception:  # pragma: no cover - 极端情况下模型无参数
        pass
    logger.info(
        "对齐器就绪: %s（加载路径 %s；请求 device=%s dtype=%s attn=%s；实测 device=%s dtype=%s）",
        name,
        load_path,
        device,
        dtype_name,
        attn_name,
        real_device,
        real_dtype,
    )


def _load_diarizer(
    name: str,
    device: str,
    token: Optional[str],
    embedding: str = "wespeaker",
    embedding_model: Optional[str] = None,
    npu_ops: str = "off",
) -> Any:
    """加载 pyannote 说话人识别管线（token 优先级：入参 > PYANNOTE_API_TOKEN > HF_TOKEN）。

    SpeakerDiarizer.from_pretrained 内部以 token= 传参并设置 HF_TOKEN 环境变量
    双保险；``npu_ops="off"`` 时走 ``pipeline.to(device)`` 整条管线搬移，
    ``npu_ops="pyanet-fp16"`` 时只搬 segmentation 并给 LSTM 打 FP16 包装
    （embedding/聚类留 CPU，失败自动回退）。

    embedding="campplus" 时加载后组件替换注入 CAM++ 中文声纹 + 3.1 式 AHC
    聚类（生效机制与模型维度由 SpeakerDiarizer 内 INFO 日志输出；模型目录
    缺失/注入失败 → 中文 RuntimeError，不静默回退）。
    """
    from ..inference.qwen3_speaker_diarizer import SpeakerDiarizer

    if token is None or str(token).strip() == "":
        token = os.environ.get("PYANNOTE_API_TOKEN") or os.environ.get("HF_TOKEN")
    token = str(token).strip() if token else None
    return SpeakerDiarizer.from_pretrained(
        name,
        use_auth_token=token if token else None,
        device=device if device else None,
        embedding=embedding,
        embedding_model=embedding_model,
        npu_ops=npu_ops,
    )


def load_extensions(
    ext_args: Any,
    model_path: Optional[str],
    served_model_names: Optional[List[str]] = None,
) -> ExtensionState:
    """加载服务扩展并执行启动校验（任一环节失败即抛异常终止启动）。

    Args:
        ext_args: serve.py 剥离出的扩展参数 Namespace（forced_aligner / diarizer /
            pyannote_token / aligner_device / diarizer_device / max_concurrent_tasks /
            gpu_reserve_mb / max_audio_seconds / max_audio_bytes /
            segment_gap_threshold / max_segment_seconds / align_batch_size /
            speaker_attribution / speaker_merge_gap / punctuation_split /
            segment_split_mode / period_split_rule / audio_chunk_boundary /
            diarization_min_speakers /
            diarization_max_speakers / diarization_clustering_threshold /
            diarizer_embedding / diarizer_embedding_model）。
        model_path: vLLM --model 值，用于加载 Qwen3ASRProcessor（CPU 常驻）。
        served_model_names: 已加载模型名列表（缺省空列表表示不校验）。

    Returns:
        ExtensionState: 扩展运行态。

    Raises:
        RuntimeError: 模型路径缺失、启动显存校验失败等（中文消息）。
        ImportError: 依赖未安装（如 pyannote.audio 缺失，消息含安装指引）。
    """
    model_path = str(model_path or "").strip()
    if not model_path:
        raise RuntimeError(
            "无法确定 ASR 模型路径（--model / --model-tag），扩展初始化中止；"
            "请以 qwen-asr-serve <model_path> 或 --model <model_path> 方式启动"
        )

    logger.info("加载 Qwen3ASRProcessor（CPU 常驻，仅 tokenizer/特征提取器）: %s", model_path)
    from ..core.transformers_backend import Qwen3ASRProcessor

    processor = Qwen3ASRProcessor.from_pretrained(model_path, fix_mistral_regex=True)

    # ---- 设备档位与运行时预算（310P/910B/generic）--------------------------
    explicit_profile = str(getattr(ext_args, "device_profile", "") or "").strip()
    profile: DeviceProfile = resolve_profile(
        explicit_profile or None,
        device=primary_device(),
    )
    # serve 阶段（vLLM 引擎初始化之前）解析的档位/主设备经 env 传入；此处已处于
    # build_app 之后、平台插件必然已加载，运行时探测更可信——不一致只告警不覆盖
    resolved_profile_arg = str(getattr(ext_args, "resolved_profile", "") or "").strip().lower()
    resolved_primary_arg = str(getattr(ext_args, "resolved_primary", "") or "").strip()
    if resolved_profile_arg and resolved_profile_arg != profile.name and not explicit_profile:
        logger.warning(
            "serve 阶段解析的设备档位为 %s，但扩展加载时探测为 %s：vLLM 参数"
            "（--dtype / --max-model-len 等）可能按旧档位注入；建议显式传 "
            "--device-profile 310p|910b 固定档位。",
            resolved_profile_arg,
            profile.name,
        )
    if resolved_primary_arg and normalize_device(resolved_primary_arg) != normalize_device(
        primary_device()
    ):
        logger.warning(
            "serve 阶段解析的主设备为 %s，但扩展加载时探测为 %s：扩展按当前探测结果"
            "执行；建议显式传 --aligner-device / --diarizer-device 固定设备。",
            resolved_primary_arg,
            primary_device(),
        )

    def _positive_int_arg(name: str, fallback: int) -> int:
        raw = getattr(ext_args, name, None)
        if raw in (None, ""):
            return int(fallback)
        try:
            value = int(raw)
        except (TypeError, ValueError):
            raise ValueError(f"--{name} 须为正整数，收到: {raw!r}") from None
        if value <= 0:
            raise ValueError(f"--{name} 须为正整数，收到: {value}")
        return value

    asr_chunk_seconds = _positive_int_arg("asr_chunk_seconds", profile.asr_chunk_seconds)
    align_chunk_seconds = _positive_int_arg("align_chunk_seconds", profile.align_chunk_seconds)
    max_asr_tokens = _positive_int_arg("max_asr_tokens", profile.max_asr_tokens)
    aligner_dtype = str(getattr(ext_args, "aligner_dtype", "auto") or "auto").strip().lower()
    if aligner_dtype == "auto":
        aligner_dtype = profile.aligner_dtype
    aligner_attn = str(getattr(ext_args, "aligner_attn", "sdpa") or "sdpa").strip().lower()
    if aligner_attn not in ("auto", "sdpa", "eager"):
        raise ValueError(
            f"未知的对齐器注意力实现: {aligner_attn!r}；可选 auto / sdpa / eager"
        )
    asr_prompt_mode = str(getattr(ext_args, "asr_prompt_mode", "auto") or "auto").strip().lower()
    if asr_prompt_mode not in ("auto", "repo", "vllm"):
        raise ValueError(
            f"未知的 ASR prompt 模式: {asr_prompt_mode!r}；可选 auto / repo / vllm"
        )

    def _num_arg(name: str, default: float) -> float:
        """解析可为零的数值参数（0 合法：超时 0 = 不超时、重查 0 = 关闭重查）。"""
        raw = getattr(ext_args, name, None)
        if raw in (None, ""):
            return float(default)
        try:
            return float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"--{name} 须为数值，收到: {raw!r}") from None

    scheduler_admission_timeout = _num_arg("scheduler_admission_timeout", 600.0)
    scheduler_recheck_interval = _num_arg("scheduler_recheck_interval", 2.0)
    scheduler_unknown_memory_grace = int(_num_arg("scheduler_unknown_memory_grace", 3))
    align_mem_base_mb = int(_num_arg("align_mem_base_mb", 512))
    align_mem_per_batch_mb = int(_num_arg("align_mem_per_batch_mb", 256))
    diar_mem_base_mb = int(_num_arg("diar_mem_base_mb", 256))
    diar_mem_per_sec_mb = _num_arg("diar_mem_per_sec_mb", 0.0625)
    logger.info(
        "设备档位 %s：分块 ASR %ss / 对齐 %ss，max_asr_tokens=%d，aligner_dtype=%s，"
        "max_model_len=%d，max_num_batched_tokens=%d（设备 %s）",
        profile.name,
        asr_chunk_seconds,
        align_chunk_seconds,
        max_asr_tokens,
        aligner_dtype,
        profile.max_model_len,
        profile.max_num_batched_tokens,
        primary_device(),
    )

    aligner_name = str(getattr(ext_args, "forced_aligner", "") or "").strip()
    diarizer_name = str(getattr(ext_args, "diarizer", "") or "").strip()
    vllm_primary = normalize_device(
        str(getattr(ext_args, "vllm_primary_device", "") or vllm_primary_device())
    )
    diarizer_npu_ops = str(getattr(ext_args, "diarizer_npu_ops", "off") or "off").strip().lower()
    if diarizer_npu_ops not in ("off", "pyanet-fp16", "pyanet-fp32"):
        raise ValueError(
            f"未知的 --diarizer-npu-ops 取值: {diarizer_npu_ops!r}；"
            "可选 off / pyanet-fp16 / pyanet-fp32"
        )
    aligner_device, diarizer_device = resolve_extension_devices(
        profile.name,
        getattr(ext_args, "aligner_device", ""),
        getattr(ext_args, "diarizer_device", ""),
        vllm_primary,
        npu_ops=diarizer_npu_ops,
    )

    aligner = None
    if aligner_name:
        logger.info(
            "加载强制对齐扩展: %s -> %s（dtype=%s，attn=%s）",
            aligner_name,
            aligner_device,
            aligner_dtype,
            aligner_attn,
        )
        aligner = _load_aligner(
            aligner_name, aligner_device, dtype=aligner_dtype, attn=aligner_attn
        )
    else:
        logger.info("对齐扩展已显式禁用（--forced-aligner 空串），不加载")

    # ---- 新增服务级参数解析 + 组合校验/告警（spec「segment 切分维度模式」
    # 「说话人数约束服务级默认」「聚类阈值服务级覆写」「CAM++ 集成」）----------
    # embedding 模式解析须在 diarizer 加载之前（campplus 参数透传加载路径）
    diarizer_embedding = str(getattr(ext_args, "diarizer_embedding", "wespeaker") or "wespeaker")
    diarizer_embedding_model = str(
        getattr(ext_args, "diarizer_embedding_model", "") or ""
    ).strip() or None
    if diarizer_embedding == "campplus":
        if not diarizer_name:
            # diarizer 整体禁用：embedding 参数无效果（diarization 关闭语义不变）
            logger.warning(
                "--diarizer-embedding campplus 与 --diarizer 显式禁用组合："
                "diarization 整体关闭，embedding 相关参数（含 --diarizer-embedding-model）"
                "无效果，按现状语义启动。"
            )
        elif not diarizer_embedding_model:
            raise RuntimeError(
                "--diarizer-embedding campplus 必须提供 --diarizer-embedding-model "
                "<目录>（CAM++ 声纹模型，如 speech_campplus_sv_zh-cn_16k-common 的本地"
                "路径）；回退上一代行为请改用 --diarizer-embedding wespeaker。"
            )
    elif diarizer_embedding_model:
        # wespeaker 模式传了模型目录：忽略 + WARNING
        logger.warning(
            "--diarizer-embedding wespeaker 模式下 --diarizer-embedding-model %s "
            "被忽略（该参数仅 campplus 模式生效），按 community-1 管线现状运行。",
            diarizer_embedding_model,
        )
        diarizer_embedding_model = None

    diarizer = None
    if diarizer_name:
        logger.info(
            "加载说话人识别扩展: %s -> %s（embedding=%s）",
            diarizer_name,
            diarizer_device,
            diarizer_embedding,
        )
        diarizer = _load_diarizer(
            diarizer_name,
            diarizer_device,
            getattr(ext_args, "pyannote_token", None),
            embedding=diarizer_embedding,
            embedding_model=diarizer_embedding_model,
            npu_ops=diarizer_npu_ops,
        )
    else:
        logger.info("说话人识别扩展已显式禁用（--diarizer 空串），不加载")

    # segment_split_mode：None = 未显式传入 → 缺省 punctuation；
    # --punctuation-split off 时 mode 恒被忽略（纯间隙行为），无论是否显式
    # 传入 mode 均输出 WARNING（spec「punctuation-split off 组合告警」字面语义）
    split_mode_raw = getattr(ext_args, "segment_split_mode", None)
    segment_split_mode = str(split_mode_raw or "punctuation")
    punctuation_split = str(getattr(ext_args, "punctuation_split", "on") or "on") == "on"
    if not punctuation_split:
        logger.warning(
            "--punctuation-split off 时 segment 切分为纯间隙/段长（word 模式含说话人"
            "变化）行为，--segment-split-mode %s 被忽略；如需标点+间隙+说话人三维混合"
            "请改为 --punctuation-split on --segment-split-mode hybrid。",
            segment_split_mode,
        )

    # period_split_rule：None = 未显式传入 → 缺省 smart；--punctuation-split off 时
    # 不参与切分，无论是否显式传入均输出 WARNING（与 segment_split_mode 同语义）
    period_rule_raw = getattr(ext_args, "period_split_rule", None)
    period_split_rule = "legacy" if str(period_rule_raw or "smart") == "legacy" else "smart"
    if not punctuation_split and period_rule_raw is not None:
        logger.warning(
            "--punctuation-split off 时不按标点切分，--period-split-rule %s 被忽略。",
            period_split_rule,
        )

    # audio_chunk_boundary：None = 未显式传入 → 缺省 vad（silero-vad 不可用时由
    # split_audio_into_chunks 自动回退能量法并只告警一次）
    audio_chunk_boundary = str(getattr(ext_args, "audio_chunk_boundary", None) or "vad")
    if audio_chunk_boundary == "vad":
        try:
            import silero_vad  # noqa: F401  # 仅探测可选依赖是否已安装

            logger.info("音频分块边界检测：silero-vad（语音停顿）")
        except Exception as exc:
            logger.warning(
                "未安装 silero-vad（%s: %s），音频分块边界回退为能量法；"
                "安装后可启用语音停顿边界（pip install silero-vad）。",
                type(exc).__name__,
                exc,
            )
    else:
        logger.info("音频分块边界检测：能量法（--audio-chunk-boundary energy）")

    # 说话人数约束服务级默认：非法组合启动即失败（fast fail，不区分 diarizer 状态）
    diar_min_raw = getattr(ext_args, "diarization_min_speakers", None)
    diar_max_raw = getattr(ext_args, "diarization_max_speakers", None)
    diarization_min_speakers = int(diar_min_raw) if diar_min_raw is not None else None
    diarization_max_speakers = int(diar_max_raw) if diar_max_raw is not None else None
    for label, value in (
        ("--diarization-min-speakers", diarization_min_speakers),
        ("--diarization-max-speakers", diarization_max_speakers),
    ):
        if value is not None and value < 1:
            raise RuntimeError(
                f"{label} 须为不小于 1 的整数（收到: {value}）；"
                "说话人数约束无意义，请修正后重启"
            )
    if (
        diarization_min_speakers is not None
        and diarization_max_speakers is not None
        and diarization_min_speakers > diarization_max_speakers
    ):
        raise RuntimeError(
            f"--diarization-min-speakers ({diarization_min_speakers}) 大于 "
            f"--diarization-max-speakers ({diarization_max_speakers})，"
            "约束自相矛盾，请修正后重启"
        )

    # 聚类阈值：argparse 已校验区间 (0, 2)，此处仅透传（应用在 diarizer 加载后
    # 防御式探测，见 qwen3_speaker_diarizer）
    diarization_clustering_threshold = getattr(ext_args, "diarization_clustering_threshold", None)
    if diarization_clustering_threshold is not None:
        diarization_clustering_threshold = float(diarization_clustering_threshold)
    diarization_min_cluster_size = getattr(ext_args, "diarization_min_cluster_size", None)
    if diarization_min_cluster_size is not None:
        diarization_min_cluster_size = int(diarization_min_cluster_size)

    # diarizer 禁用时说话人调优参数无效果（告警但不阻断，比照 embedding 先例）
    if not diarizer_name:
        ineffective = [
            flag
            for flag, value in (
                ("--diarization-min-speakers", diarization_min_speakers),
                ("--diarization-max-speakers", diarization_max_speakers),
                ("--diarization-clustering-threshold", diarization_clustering_threshold),
                ("--diarization-min-cluster-size", diarization_min_cluster_size),
            )
            if value is not None
        ]
        if ineffective:
            logger.warning(
                "--diarizer 显式禁用时 %s 无效果（diarization 整体关闭），按现状语义启动。",
                " / ".join(ineffective),
            )

    # 聚类超参防御式应用（diarizer 加载后 best-effort，全部机制不可用则 WARNING
    # 后正常启动——spec「聚类阈值服务级覆写」：AHC 路径 instantiate 为预期主机制）
    if diarizer is not None:
        # min_cluster_size 仅 campplus/AHC 路径存在（wespeaker 走 VBx+PLDA，无该超参）
        if diarization_min_cluster_size is not None and str(diarizer_embedding) != "campplus":
            logger.warning(
                "--diarization-min-cluster-size %s 仅 --diarizer-embedding campplus "
                "生效（当前 embedding=%s 走 VBx+PLDA 聚类，无此超参），已忽略。",
                diarization_min_cluster_size,
                diarizer_embedding,
            )
            diarization_min_cluster_size = None

        hparams: Dict[str, Any] = {}
        if diarization_clustering_threshold is not None:
            hparams["threshold"] = diarization_clustering_threshold
        if diarization_min_cluster_size is not None:
            hparams["min_cluster_size"] = diarization_min_cluster_size
        if hparams:
            # 多超参必须一次性写入：pyannote instantiate 只覆盖 dict 给出的键，
            # 分次调用一旦中途失败会留下"部分生效"的中间态，日志无法判断实际配置。
            # 仅阈值一项时沿用既有 apply_clustering_threshold（保留其 hparams 备选探测）。
            if len(hparams) == 1 and "threshold" in hparams:
                mechanism = diarizer.apply_clustering_threshold(
                    diarization_clustering_threshold
                )
            else:
                mechanism = diarizer.apply_clustering_hparams(**hparams)
            if mechanism:
                logger.info(
                    "说话人聚类超参已覆写为 %s（生效机制: %s；threshold 调低更倾向"
                    "拆分说话人、过度调低会过分割一人成多；min_cluster_size 调低可"
                    "保留发言很少的说话人、设为 1 关闭小簇合并）",
                    hparams,
                    mechanism,
                )
            else:
                logger.warning(
                    "聚类超参 %s 应用失败：当前管线不支持任一探测机制"
                    "（instantiate 超参 / clustering 组件 instantiate / 属性直写），"
                    "将按管线默认超参运行。",
                    hparams,
                )

    scheduler = GpuScheduler(
        max_concurrent_tasks=int(getattr(ext_args, "max_concurrent_tasks", 2) or 2),
        gpu_reserve_mb=int(getattr(ext_args, "gpu_reserve_mb", 1024) or 1024),
        devices=_device_roles(vllm_primary, aligner, aligner_device, diarizer, diarizer_device),
        admission_timeout_sec=scheduler_admission_timeout,
        recheck_interval_sec=scheduler_recheck_interval,
        unknown_memory_grace=scheduler_unknown_memory_grace,
    )

    align_batch = int(getattr(ext_args, "align_batch_size", 4) or 4)
    # merge_gap 显式 0 合法（不合并），不能走 `or 默认值` 的 falsy 回退
    merge_gap_raw = getattr(ext_args, "speaker_merge_gap", None)
    speaker_merge_gap = float(merge_gap_raw) if merge_gap_raw is not None else 2.0

    # 启动快速失败校验（仅扩展启用时）：按设备最小瞬态需求——
    # max_concurrent_tasks=1、align_batch_size、30s 音频——空闲不足即抛 RuntimeError
    if aligner is not None or diarizer is not None:
        budget_aligner = aligner_device if aligner is not None else "cpu"
        budget_diarizer = diarizer_device if diarizer is not None else "cpu"
        min_need = estimate_task_need_mb(
            align_batch,
            30,
            budget_aligner,
            budget_diarizer,
            align_base_mb=align_mem_base_mb,
            align_per_batch_mb=align_mem_per_batch_mb,
            diar_base_mb=diar_mem_base_mb,
            diar_per_sec_mb=diar_mem_per_sec_mb,
        )
        logger.info("执行设备显存启动校验（按设备最小瞬态需求 %s）", min_need)
        scheduler.start_up_validate(min_need)

    return ExtensionState(
        aligner=aligner,
        diarizer=diarizer,
        processor=processor,
        scheduler=scheduler,
        aligner_device=aligner_device,
        diarizer_device=diarizer_device,
        diarizer_npu_ops=diarizer_npu_ops,
        diarizer_npu_ops_state=str(
            getattr(diarizer, "_npu_ops_state", "off") if diarizer is not None else "off"
        ),
        device_profile=profile.name,
        asr_chunk_seconds=asr_chunk_seconds,
        align_chunk_seconds=align_chunk_seconds,
        max_asr_tokens=max_asr_tokens,
        aligner_dtype=aligner_dtype,
        aligner_attn=aligner_attn,
        asr_prompt_mode=asr_prompt_mode,
        max_model_len=profile.max_model_len,
        max_num_batched_tokens=profile.max_num_batched_tokens,
        scheduler_admission_timeout=scheduler_admission_timeout,
        scheduler_recheck_interval=scheduler_recheck_interval,
        scheduler_unknown_memory_grace=scheduler_unknown_memory_grace,
        align_mem_base_mb=align_mem_base_mb,
        align_mem_per_batch_mb=align_mem_per_batch_mb,
        diar_mem_base_mb=diar_mem_base_mb,
        diar_mem_per_sec_mb=diar_mem_per_sec_mb,
        segment_gap_threshold=float(getattr(ext_args, "segment_gap_threshold", 2.0) or 2.0),
        max_segment_seconds=float(getattr(ext_args, "max_segment_seconds", 30.0) or 30.0),
        speaker_attribution=str(getattr(ext_args, "speaker_attribution", "word") or "word"),
        speaker_merge_gap=speaker_merge_gap,
        punctuation_split=punctuation_split,
        segment_split_mode=segment_split_mode,
        period_split_rule=period_split_rule,
        audio_chunk_boundary=audio_chunk_boundary,
        diarization_min_speakers=diarization_min_speakers,
        diarization_max_speakers=diarization_max_speakers,
        diarization_clustering_threshold=diarization_clustering_threshold,
        diarization_min_cluster_size=diarization_min_cluster_size,
        diarizer_embedding=diarizer_embedding,
        diarizer_embedding_model=diarizer_embedding_model,
        max_audio_seconds=float(getattr(ext_args, "max_audio_seconds", 3600.0) or 3600.0),
        max_audio_bytes=int(getattr(ext_args, "max_audio_bytes", 500 * 1024 * 1024) or 500 * 1024 * 1024),
        align_batch_size=align_batch,
        served_model_names=list(served_model_names or []),
        vllm_primary_device=vllm_primary,
    )
