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
qwen-asr-serve：vLLM OpenAI 兼容服务的组装式入口（Ascend 分支，vLLM 0.23）。

流程：

1. 从 argv 剥离扩展参数（剩余参数原样转发 vLLM CLI，语义不变）；
2. 解析设备档位（``--device-profile auto`` → 按 NPU 型号识别 310P/910B），
   按档位注入 ``--dtype`` / ``--max-model-len`` / ``--max-num-batched-tokens``，
   并按需自动注入 ``--gpu-memory-utilization 0.70``（用户显式指定时不覆盖）；
3. 扩展启用时：把扩展参数写入 ``QWEN_ASR_EXT_CONFIG``，并追加
   ``--middleware qwen_asr.service.ascend_app:QwenAsrMiddleware``——由 vLLM
   0.23 的**公开中间件机制**在 app 构建期加载扩展（processor CPU 常驻 +
   aligner/diarizer 按设备 + 显存启动校验），请求期接管
   ``/v1/audio/transcriptions`` 与 ``/health/detail``；
4. 以 ``<prog> serve <剩余参数>`` 转发 vLLM CLI 启动。

Qwen3-ASR 为 vLLM 0.19+ 原生模型，本入口**不注册自定义 vLLM 模型**；
``--diarizer ""`` / ``--forced-aligner ""`` 显式禁用时：不加载扩展、不注入
gpu_memory_utilization、不追加中间件，行为与纯 vLLM 包装一致。
"""

import argparse
import json
import logging
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

from qwen_asr.service.device import (
    DeviceProfile,
    detection_report,
    primary_device,
    resolve_profile,
)
from qwen_asr.service.extensions import should_inject_gmu, vllm_primary_device
from qwen_asr.service.middleware import (
    extract_served_model_names,
    gpu_memory_utilization_specified,
    scan_flag_values,
)

try:
    from vllm.entrypoints.cli.main import main as vllm_main
except Exception as e:  # pragma: no cover - 仅在缺 vLLM 环境触发
    raise ImportError(
        "vLLM is not available. Ascend 部署请使用含 vLLM/vLLM Ascend 的镜像"
        "（本分支不再通过 pip extra 安装 CUDA 版 vllm）。"
    ) from e

logger = logging.getLogger(__name__)

#: 单卡默认拓扑自动注入的 vLLM 显存预分配比例（spec 显存预算方案，A10 双并发自洽）
AUTO_GPU_MEMORY_UTILIZATION = "0.70"

#: 扩展配置环境变量（middleware 无法接收 CLI 参数，经环境变量传递）
EXT_CONFIG_ENV = "QWEN_ASR_EXT_CONFIG"

#: 扩展中间件入口（vLLM 0.23 公开 `--middleware` 机制：类 → add_middleware）。
#:
#: **必须用点号分隔**：vLLM 0.23 的加载逻辑是
#: ``module_path, object_name = middleware.rsplit(".", 1)`` 再
#: ``getattr(importlib.import_module(module_path), object_name)``；
#: 写成 ``module:Class`` 会让 vLLM 把冒号后的整串当作属性名，报
#: ``AttributeError: module 'qwen_asr.service' has no attribute 'ascend_app:QwenAsrMiddleware'``。
MIDDLEWARE_TARGET = "qwen_asr.service.ascend_app.QwenAsrMiddleware"


# ---------------------------------------------------------------------------
# 扩展参数定义与剥离（纯函数，可离线单测）
# ---------------------------------------------------------------------------


def _non_negative_float(value: str) -> float:
    """argparse type：非负浮点（``--speaker-merge-gap`` 负值启动即报错）。"""
    try:
        parsed = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"须为数值，收到: {value!r}")
    if parsed < 0:
        raise argparse.ArgumentTypeError(f"不能为负数，收到: {value}")
    return parsed


def _clustering_threshold(value: str) -> float:
    """argparse type：聚类阈值合法区间 ``0 < t < 2``（0 / 2.5 等启动即报错）。"""
    try:
        parsed = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"须为数值，收到: {value!r}")
    if not (0 < parsed < 2):
        raise argparse.ArgumentTypeError(
            f"须在开区间 (0, 2) 内（收到: {value}）；调低更倾向拆分说话人，"
            "过度调低会过分割一人成多"
        )
    return parsed


def _positive_int(value: str) -> int:
    """argparse type：正整数（0 / 负数 / 非整数启动即报错）。"""
    try:
        parsed = int(str(value).strip())
    except ValueError:
        raise argparse.ArgumentTypeError(f"须为整数，收到: {value!r}")
    if parsed < 1:
        raise argparse.ArgumentTypeError(f"须为不小于 1 的整数（收到: {parsed}）")
    return parsed


def build_extension_parser() -> argparse.ArgumentParser:
    """扩展参数定义（默认值逐项对应 spec MODIFIED Requirement）。

    注意 ``allow_abbrev=False``：防止 vLLM 的 ``--max-num-seqs`` 等未知参数被
    argparse 前缀缩写误匹配到本解析器的 ``--max-*`` 扩展参数导致解析歧义报错。
    """
    parser = argparse.ArgumentParser(
        prog="qwen-asr-serve",
        add_help=False,
        allow_abbrev=False,
        description="qwen-asr-serve 扩展参数（剥离后剩余参数原样转发 vLLM CLI）",
    )
    parser.add_argument(
        "--forced-aligner",
        default="Qwen/Qwen3-ForcedAligner-0.6B",
        help="强制对齐模型名/本地路径；显式传空串（--forced-aligner \"\"）禁用",
    )
    parser.add_argument(
        "--diarizer",
        default="pyannote/speaker-diarization-community-1",
        help="说话人识别管线名/本地路径（可配 legacy pyannote/speaker-diarization-3.1）；显式空串禁用",
    )
    parser.add_argument(
        "--pyannote-token",
        default=None,
        help="HuggingFace 访问令牌（pyannote 门控模型必填）；缺省依次取环境变量 "
        "PYANNOTE_API_TOKEN / HF_TOKEN",
    )
    parser.add_argument(
        "--aligner-device",
        default=None,
        help="对齐模型设备（缺省跟随 vLLM 主设备：npu:0 / cuda:0 / cpu）",
    )
    parser.add_argument(
        "--diarizer-device",
        default=None,
        help="说话人识别设备（缺省跟随 vLLM 主设备：npu:0 / cuda:0 / cpu）",
    )
    parser.add_argument(
        "--diarizer-npu-ops",
        choices=["off", "pyanet-fp16", "pyanet-fp32"],
        default="off",
        help="说话人识别 NPU 算子开关（缺省 off）：只把 segmentation 搬到 NPU，"
        "embedding/聚类留 CPU，失败自动回退 CPU。pyanet-fp16=LSTM 输入 FP16（910B）；"
        "pyanet-fp32=LSTM 保持 FP32（310P 实验性）。开启且未显式指定 "
        "--diarizer-device 时默认使用主设备",
    )
    parser.add_argument("--max-concurrent-tasks", type=int, default=2, help="segment 任务最大并发数")
    parser.add_argument("--gpu-reserve-mb", type=int, default=1024, help="每设备显存安全余量（MB）")
    parser.add_argument("--max-audio-seconds", type=float, default=3600.0, help="音频时长上限（秒）")
    parser.add_argument("--max-audio-bytes", type=int, default=500 * 1024 * 1024, help="音频体积上限（字节，默认 500MB）")
    parser.add_argument(
        "--segment-gap-threshold",
        type=float,
        default=2.0,
        help="相邻词之间无句末标点时触发切分的静音间隙阈值（秒）；句末标点处恒切分",
    )
    parser.add_argument("--max-segment-seconds", type=float, default=30.0, help="segment 最大段长（秒）")
    parser.add_argument("--align-batch-size", type=int, default=4, help="对齐批大小（亦为标准模式 ASR 并发上限）")
    parser.add_argument(
        "--speaker-attribution",
        choices=["word", "segment"],
        default="word",
        help="说话人归属模式：word（默认，词中点投票 + 洞填充 + 说话人变化切分 + "
        "同人二次聚合）/ segment（段级重叠投票，升级前行为）",
    )
    parser.add_argument(
        "--speaker-merge-gap",
        type=_non_negative_float,
        default=2.0,
        help="word 模式同人相邻段合并阈值（秒，默认 2.0；0 表示不合并；仅 word 模式生效）",
    )
    parser.add_argument(
        "--punctuation-split",
        choices=["on", "off"],
        default="on",
        help="句末标点硬切分开关（默认 on；off 为纯间隙切分，完整旧行为回退组合为 "
        "off + --segment-gap-threshold 0.8）",
    )
    parser.add_argument(
        "--segment-split-mode",
        choices=["punctuation", "hybrid"],
        default=None,
        help="segment 切分维度模式（缺省 punctuation；仅 --punctuation-split on 生效）："
        "punctuation（只按句末标点 + 段长兜底切分，静音间隙与句中说话人变化均不切）/ "
        "hybrid（标点 + 间隙 + 说话人变化三维混合，上一代行为；--segment-gap-threshold "
        "与 --speaker-merge-gap 仅此模式生效）",
    )
    parser.add_argument(
        "--period-split-rule",
        choices=["smart", "legacy"],
        default=None,
        help="ASCII 句点切分规则（缺省 smart；仅 --punctuation-split on 生效）："
        "smart（小数 3.14、常见缩写 Mr./No.、点后紧跟字母的 U.S.A./域名不切）/ "
        "legacy（任何句点都切，上一代行为）",
    )
    parser.add_argument(
        "--audio-chunk-boundary",
        choices=["vad", "energy"],
        default=None,
        help="长音频分块的边界检测（缺省 vad）：vad（silero-vad 在目标切点 ±5s 内找"
        "语音停顿，silero-vad 不可用时自动回退能量法）/ energy（最低能量点，上一代行为）",
    )
    parser.add_argument(
        "--device-profile",
        choices=["auto", "310p", "910b", "generic"],
        default=None,
        help="设备档位（缺省 auto）：310p（300I Duo：FP16/120s 块/max_model_len 4096/"
        "max_tokens 512）/ 910b（BF16/180s 块/8192/4096）/ generic（未知设备保守档）",
    )
    parser.add_argument(
        "--asr-chunk-seconds",
        type=_positive_int,
        default=None,
        help="ASR 单块输入上限（秒），缺省按设备档位（310p=120 / 910b=180）",
    )
    parser.add_argument(
        "--align-chunk-seconds",
        type=_positive_int,
        default=None,
        help="强制对齐单块输入上限（秒），缺省按设备档位；硬上限 180s",
    )
    parser.add_argument(
        "--max-asr-tokens",
        type=_positive_int,
        default=None,
        help="ASR 生成 max_tokens，缺省按设备档位（310p=512 / 910b=4096）；"
        "必须小于 max-model-len 留出输出空间",
    )
    parser.add_argument(
        "--aligner-dtype",
        choices=["auto", "float16", "bfloat16", "float32"],
        default=None,
        help="对齐器加载 dtype（缺省 auto：310p→float16，910b→bfloat16；cpu 强制 float32）",
    )
    parser.add_argument(
        "--aligner-attn",
        choices=["auto", "sdpa", "eager"],
        default=None,
        help="对齐器注意力实现（缺省 sdpa）：显式指定可避免 checkpoint config 预置 "
        "flash_attention_2 时在 NPU 上加载/前向失败；auto=交给 config 决定",
    )
    parser.add_argument(
        "--asr-prompt-mode",
        choices=["auto", "repo", "vllm"],
        default=None,
        help="ASR prompt 模式（缺省 auto）：repo=仓库 transformers processor 的 chat "
        "template；vllm=按 vLLM 原生 Qwen3-ASR 约定只放音频占位符；auto=先用 repo、"
        "失败回退 vllm（各只重试一次）",
    )
    parser.add_argument(
        "--scheduler-admission-timeout",
        type=float,
        default=None,
        help="segment 任务排队等待显存准入的超时（秒，缺省 600；0 表示不超时）："
        "超时返回 503，避免请求永久挂起",
    )
    parser.add_argument(
        "--scheduler-recheck-interval",
        type=float,
        default=None,
        help="队列非空时的显存周期重查间隔（秒，缺省 2.0；0 关闭重查）",
    )
    parser.add_argument(
        "--scheduler-unknown-memory-grace",
        type=int,
        default=None,
        help="显存查询连续失败多少次后把该设备降级为仅并发数限制（缺省 3）",
    )
    parser.add_argument(
        "--align-mem-base-mb",
        type=int,
        default=None,
        help="对齐阶段瞬态显存预估的固定工作余量（MB，缺省 512，GPU 经验值）",
    )
    parser.add_argument(
        "--align-mem-per-batch-mb",
        type=int,
        default=None,
        help="对齐阶段每 batch 的瞬态显存增量（MB，缺省 256）",
    )
    parser.add_argument(
        "--diar-mem-base-mb",
        type=int,
        default=None,
        help="说话人识别瞬态显存预估的工作区（MB，缺省 256）",
    )
    parser.add_argument(
        "--diar-mem-per-sec-mb",
        type=float,
        default=None,
        help="说话人识别每秒音频的瞬态显存增量（MB，缺省 0.0625）",
    )
    parser.add_argument(
        "--diarization-min-speakers",
        type=int,
        default=None,
        help="说话人数下限服务级默认（None 不约束；请求级 min_speakers 未传时回退到此值，"
        "透传 pyannote 聚类约束，缓解相近说话人被合并）",
    )
    parser.add_argument(
        "--diarization-max-speakers",
        type=int,
        default=None,
        help="说话人数上限服务级默认（None 不约束；请求级 max_speakers 未传时回退到此值）",
    )
    parser.add_argument(
        "--diarization-clustering-threshold",
        type=_clustering_threshold,
        default=None,
        help="说话人聚类阈值服务级覆写（合法区间 (0, 2)；None = 管线默认，具体值以部署机"
        "模型 config.yaml 为准；调低更倾向拆分说话人，过度调低会过分割一人成多）",
    )
    parser.add_argument(
        "--diarization-min-cluster-size",
        type=_positive_int,
        default=None,
        help="说话人聚类最小簇大小服务级覆写（仅 --diarizer-embedding campplus 生效；"
        "None = 管线默认 12）。聚类结束后样本数少于该值的簇会被合并到最近簇——"
        "**发言很少的说话人（只说几句话）会被整个吞掉并误并入他人**。"
        "此类场景建议设小值（如 2~4）保留小簇；设为 1 等于关闭小簇合并，"
        "需配合 --diarization-clustering-threshold 防止过分割一人成多",
    )
    parser.add_argument(
        "--diarizer-embedding",
        choices=["wespeaker", "campplus"],
        default="wespeaker",
        help="diarization 声纹向量化模式：wespeaker（默认，community-1 管线现状）/ "
        "campplus（中文域 CAM++ 声纹 + 3.1 式 AHC 余弦聚类，缓解中文男声相近被合并；"
        "需配 --diarizer-embedding-model）",
    )
    parser.add_argument(
        "--diarizer-embedding-model",
        default=None,
        help="CAM++ 声纹模型本地目录（--diarizer-embedding campplus 时必填；wespeaker "
        "模式下传入被忽略并告警）",
    )
    return parser


def split_extension_args(argv: List[str]) -> Tuple[argparse.Namespace, List[str]]:
    """从 argv 剥离扩展参数；剩余参数（含未知参数）按原顺序原样保留。

    Returns:
        (ext_args, rest)：ext_args 为扩展参数 Namespace（未传项取默认值），
        rest 为剥离后剩余 argv（vLLM CLI 语义不变）。
    """
    parser = build_extension_parser()
    ext_args, rest = parser.parse_known_args(argv)
    return ext_args, rest


def extract_model_path(rest: List[str]) -> str:
    """从剩余 argv 提取 ASR 模型路径（供 processor 加载）。

    优先首个非 flag 位置参数（``qwen-asr-serve <model> --flags`` 常规形态），
    其次 ``--model`` / ``--model-tag`` 取值；均无则返回空串。
    限制：位于 flag 之后的位置参数（如 ``--port 8000 /model``）无法识别，
    请使用 ``--model`` 显式指定。
    """
    for token in rest:
        if token.startswith("-"):
            break  # 位置参数只可能在首个 flag 之前
        return token
    for flag in ("--model", "--model-tag"):
        values = scan_flag_values(rest, flag)
        if values:
            return values[-1]
    return ""


def maybe_inject_profile_args(rest: List[str], profile: DeviceProfile) -> List[str]:
    """按设备档位注入 vLLM 上下文/token/dtype 参数（用户显式指定时不覆盖）。

    - 310P：``--dtype float16``、``--max-model-len 4096``、
      ``--max-num-batched-tokens 4096``；
    - 910B：不注入 dtype（BF16 auto）、``--max-model-len 8192``、
      ``--max-num-batched-tokens 8192``。
    """
    out = list(rest)
    if profile.vllm_dtype and not scan_flag_values(out, "--dtype"):
        out += ["--dtype", profile.vllm_dtype]
        logger.warning(
            "设备档位 %s：未显式指定 --dtype，自动注入 %s",
            profile.name,
            profile.vllm_dtype,
        )
    if not scan_flag_values(out, "--max-model-len"):
        out += ["--max-model-len", str(profile.max_model_len)]
        logger.warning(
            "设备档位 %s：未显式指定 --max-model-len，自动注入 %d"
            "（上下文越大显存占用越高，310P 上尤其明显，不要随意调大）",
            profile.name,
            profile.max_model_len,
        )
    if not scan_flag_values(out, "--max-num-batched-tokens"):
        out += ["--max-num-batched-tokens", str(profile.max_num_batched_tokens)]
        logger.warning(
            "设备档位 %s：未显式指定 --max-num-batched-tokens，自动注入 %d",
            profile.name,
            profile.max_num_batched_tokens,
        )
    return out


def maybe_inject_gpu_memory_utilization(
    rest: List[str],
    ext_args: argparse.Namespace,
    primary: Optional[str] = None,
) -> List[str]:
    """单卡默认拓扑下自动注入 ``--gpu-memory-utilization``（spec 自动调整规则）。

    仅当任一扩展启用、其设备与 vLLM 主设备（``npu:0`` / ``cuda:0``）相同、且用户
    未显式指定该参数时注入 0.70 并打日志；扩展禁用或独立设备时不注入
    （vLLM 可用满默认值）。
    """
    aligner_enabled = bool(str(ext_args.forced_aligner or "").strip())
    diarizer_enabled = bool(str(ext_args.diarizer or "").strip())
    if not aligner_enabled and not diarizer_enabled:
        return rest  # 扩展全部禁用：行为与现状一致，不注入
    user_specified = gpu_memory_utilization_specified(rest)
    primary = primary or vllm_primary_device()
    aligner_dev = str(ext_args.aligner_device or primary) if aligner_enabled else "cpu"
    diarizer_dev = str(ext_args.diarizer_device or primary) if diarizer_enabled else "cpu"
    if not should_inject_gmu(aligner_dev, diarizer_dev, user_specified, primary=primary):
        return rest
    logger.warning(
        "检测到对齐/说话人扩展与 vLLM 共用主设备 %s，且未显式指定 "
        "--gpu-memory-utilization：自动注入 %s 为扩展模型预留显存（依据 spec 显存"
        "预算方案；如需自定义请显式传 --gpu-memory-utilization）。",
        primary,
        AUTO_GPU_MEMORY_UTILIZATION,
    )
    return rest + ["--gpu-memory-utilization", AUTO_GPU_MEMORY_UTILIZATION]


# ---------------------------------------------------------------------------
# 扩展注入（vLLM 0.23 公开 --middleware 机制，不再 monkey-patch api_server）
# ---------------------------------------------------------------------------


def _export_extension_config(
    ext_args: argparse.Namespace,
    model_path: str,
    served_model_names: List[str],
    resolved_profile: str = "",
    resolved_primary: str = "",
) -> None:
    """把扩展参数写入环境变量，供 ``QwenAsrMiddleware.__init__`` 加载扩展。

    vLLM 的 ``--middleware`` 只按 import path 实例化类、不接受构造参数；
    环境变量是同一进程内唯一的配置通道。参数均为 JSON 可序列化的标量/列表。

    ``resolved_profile`` / ``resolved_primary`` 是**本阶段**（vLLM 引擎初始化之前）
    的探测结果，仅供中间件比对与告警：中间件在 ``build_app`` 之后会重新探测，
    若两者不一致说明平台插件尚未加载，vLLM 参数注入可能用错了档位。
    """
    payload = {
        "ext_args": {key: value for key, value in vars(ext_args).items()},
        "model_path": str(model_path),
        "served_model_names": list(served_model_names or []),
        "resolved_profile": str(resolved_profile or ""),
        "resolved_primary": str(resolved_primary or ""),
    }
    os.environ[EXT_CONFIG_ENV] = json.dumps(payload, ensure_ascii=False)


def _reject_multi_api_server(rest: List[str]) -> None:
    """扩展启用时拒绝 ``--api-server-count > 1``（快速失败，防显存翻倍）。

    多 API server 进程会各自加载一份 aligner/diarizer 并各自执行启动显存校验，
    NPU 显存与模型权重占用翻倍；扩展注入经 ``--middleware`` 虽能生效，但不适合
    单机多进程。多实例请用"多个单进程容器 + 负载均衡"（见部署手册双实例章节）。
    """
    values = scan_flag_values(rest, "--api-server-count")
    for value in values:
        try:
            count = int(str(value).strip())
        except ValueError:
            continue
        if count > 1:
            raise RuntimeError(
                f"qwen-asr-serve 扩展（segment 时间戳/说话人识别）不支持 "
                f"--api-server-count > 1（当前 {count}）：每个 API server 进程会各自"
                "加载一份扩展模型，NPU 显存翻倍。请移除该参数（默认 1），多实例用"
                "多个单进程容器 + 负载均衡部署。"
            )


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> None:
    """组装式入口：剥离扩展参数 → 注入 profile/gmu → 追加 --middleware → 转发 vLLM CLI。

    扩展启用时不再 monkey-patch vLLM，而是把执行配置写入
    ``QWEN_ASR_EXT_CONFIG``，并通过 vLLM 0.23 的公开 ``--middleware`` 参数挂载
    ``QwenAsrMiddleware``（它在 app 构建期加载扩展、在请求期懒解析 engine_client）。
    """
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    ext_args, rest = split_extension_args(raw_argv)
    served_model_names = extract_served_model_names(rest)
    model_path = extract_model_path(rest)
    primary = vllm_primary_device()
    profile = resolve_profile(getattr(ext_args, "device_profile", None), device=primary)

    # 探测可观测性 + 昇腾环境特征与探测结果冲突时的显式告警（本阶段早于 vLLM
    # 平台插件初始化，探测可能偏保守；中间件会在 build_app 之后重新探测并比对）
    report = detection_report()
    logger.info("设备探测（serve 阶段，早于 vLLM 平台初始化）：%s", report)
    ascend_hint = bool(report.get("torchNpuImportable")) or bool(
        report.get("ascendVisibleDevices")
    )
    if ascend_hint and report.get("vendor") != "npu" and not getattr(ext_args, "device_profile", None):
        logger.warning(
            "检测到昇腾环境特征（torch_npu 可导入=%s，ASCEND_VISIBLE_DEVICES=%s）"
            "但未探测到可用 NPU：本次按 %s 档位注入 vLLM 参数、扩展设备落到 %s。"
            "请确认容器已挂载 NPU 设备（/dev/davinci* 等），或显式传 "
            "--device-profile 310p|910b 与 --aligner-device/--diarizer-device。",
            report.get("torchNpuImportable"),
            report.get("ascendVisibleDevices"),
            profile.name,
            primary,
        )

    rest = maybe_inject_profile_args(rest, profile)
    rest = maybe_inject_gpu_memory_utilization(rest, ext_args, primary=primary)

    extensions_enabled = bool(str(ext_args.forced_aligner or "").strip()) or bool(
        str(ext_args.diarizer or "").strip()
    )
    if extensions_enabled:
        _reject_multi_api_server(rest)
        if not model_path:
            raise RuntimeError(
                "扩展启用但无法确定 ASR 模型路径（--model / 位置参数）；"
                "请以 qwen-asr-serve <model_path> 方式启动"
            )
        _export_extension_config(
            ext_args,
            model_path,
            served_model_names,
            resolved_profile=profile.name,
            resolved_primary=primary,
        )
        rest = rest + ["--middleware", MIDDLEWARE_TARGET]
        logger.info(
            "扩展注入方式：vLLM --middleware %s（设备档位 %s，主设备 %s）",
            MIDDLEWARE_TARGET,
            profile.name,
            primary,
        )
    else:
        logger.info(
            "扩展模型全部禁用（--forced-aligner/--diarizer 显式空串），"
            "qwen-asr-serve 以纯 vLLM 模式启动（行为与现状一致）"
        )

    sys.argv = [sys.argv[0] if sys.argv else "qwen-asr-serve", "serve", *rest]
    vllm_main()


if __name__ == "__main__":
    main()
