# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
"""qwen-asr-serve 的 ASR 选卡辅助（纯标准库，必须在 CUDA 初始化前调用）。

背景：容器内 vLLM 固定占用 ``CUDA_VISIBLE_DEVICES`` 顺序下的 ``cuda:0``；而
Docker ``--gpus '"device=2,0,1"'`` 的设备列表会被 nvidia-container-runtime 排序
（容器内编号仍与宿主机一致），另在容器上直接覆写 ``CUDA_VISIBLE_DEVICES`` 又可能
被 toolkit 以"与 NVIDIA_VISIBLE_DEVICES 顺序不一致"拒绝启动。

做法：由服务进程在启动早期（导入 vllm/torch 之前）重写**进程内**
``os.environ["CUDA_VISIBLE_DEVICES"]``：把 ``--asr-devices`` 指定的卡排到最前，
其余可见卡按原顺序跟在后面；再把对齐/说话人设备参数从"容器原始编号"映射到
重排后的新编号（例如 3 卡 ``--asr-devices 2 --aligner-device cuda:1`` 时，
``cuda:1`` 映射为 ``cuda:2``）。子进程（vLLM EngineCore）继承该环境变量。
"""

import os
from typing import List, Optional, Sequence, Tuple

__all__ = [
    "parse_asr_devices",
    "compute_order",
    "remap_device",
    "apply_early_gpu_order",
    "get_order_state",
    "reset_order_state",
    "self_test",
]

#: (容器原始可见卡, 重排后顺序, ASR 卡列表)；未启用 --asr-devices 时为 None
_ORDER_STATE: Optional[Tuple[List[str], List[str], List[str]]] = None


def _clean_id(token: object) -> str:
    """规范化单个设备标识（去空白、去 ``cuda:`` 前缀）。"""
    text = str(token).strip()
    if text.lower().startswith("cuda:"):
        text = text[5:].strip()
    return text


def _scan_values(argv: Sequence[str], flag: str) -> List[str]:
    """扫描 argv 中某 flag 的全部取值（兼容 ``--flag value`` 与 ``--flag=value``）。"""
    items = list(argv)
    values: List[str] = []
    i = 0
    while i < len(items):
        token = items[i]
        if token == flag and i + 1 < len(items):
            values.append(items[i + 1])
            i += 2
            continue
        if token.startswith(flag + "="):
            values.append(token.split("=", 1)[1])
        i += 1
    return values


def parse_asr_devices(argv: Sequence[str]) -> Optional[List[str]]:
    """解析 ``--asr-devices``（``2`` / ``2,3`` / ``cuda:2,3``）；未传/关闭返回 None。"""
    raw_values = _scan_values(argv, "--asr-devices")
    if not raw_values:
        return None
    raw = str(raw_values[-1]).strip()
    if raw.lower() in ("", "none", "off"):
        return None
    devices = [_clean_id(part) for part in raw.split(",")]
    devices = [d for d in devices if d]
    if not devices:
        return None
    if len(set(devices)) != len(devices):
        raise ValueError(f"--asr-devices 含重复卡: {raw!r}")
    return devices


def compute_order(original: Sequence[str], asr: Sequence[str]) -> List[str]:
    """计算重排后的设备顺序：ASR 卡在前（保持给定顺序），其余卡按原顺序跟随。

    ``original`` 为容器启动时 ``CUDA_VISIBLE_DEVICES`` 的原始列表（容器内编号
    顺序）；``asr`` 中的每一项都必须出现在 ``original`` 中。
    """
    orig = [_clean_id(x) for x in original if _clean_id(x)]
    wanted = [_clean_id(x) for x in asr if _clean_id(x)]
    if not wanted:
        raise ValueError("--asr-devices 不能为空")
    missing = [d for d in wanted if d not in orig]
    if missing:
        raise ValueError(
            f"--asr-devices 中的设备 {','.join(missing)} 不在容器可见 GPU 列表 "
            f"{','.join(orig)} 中（编号以容器内原始顺序为准，可在容器内执行 "
            "`echo $CUDA_VISIBLE_DEVICES` 确认）"
        )
    return wanted + [d for d in orig if d not in wanted]


def remap_device(
    device: Optional[str],
    original: Sequence[str],
    ordered: Sequence[str],
) -> Optional[str]:
    """把扩展设备（按容器原始编号给出的 ``cuda:N``）映射为重排后的 ``cuda:M``。

    ``cpu`` / 空串 / 非 cuda 字符串原样返回；``cuda``（无序号）视作原始 ``cuda:0``；
    ``cuda:N`` 的 ``N`` 是容器原始可见列表下标。
    """
    if device is None:
        return None
    text = str(device).strip()
    if not text or text.lower() == "cpu":
        return text
    lowered = text.lower()
    if lowered == "cuda":
        index = 0
    elif lowered.startswith("cuda:"):
        try:
            index = int(text.split(":", 1)[1])
        except ValueError:
            return text
    else:
        return text
    orig = [_clean_id(x) for x in original]
    order = [_clean_id(x) for x in ordered]
    if not (0 <= index < len(orig)):
        raise ValueError(
            f"扩展设备 {text!r} 超出容器可见 GPU 数量（原始编号 0..{len(orig) - 1}）"
        )
    target = orig[index]
    if target not in order:
        raise ValueError(
            f"扩展设备 {text!r} 映射失败：{target!r} 不在重排后设备列表 {order} 中"
        )
    return f"cuda:{order.index(target)}"


def apply_early_gpu_order(
    argv: Sequence[str],
) -> Optional[Tuple[List[str], List[str], List[str]]]:
    """解析 ``--asr-devices`` 并重写进程内 ``CUDA_VISIBLE_DEVICES``（幂等）。

    未传 ``--asr-devices`` 时不做任何事返回 None。必须在使用 CUDA 之前调用
    （本函数不导入 torch/vllm，仅读写 ``os.environ``）。
    """
    global _ORDER_STATE
    asr = parse_asr_devices(argv)
    if asr is None:
        return None
    original = [
        _clean_id(x)
        for x in str(os.environ.get("CUDA_VISIBLE_DEVICES", "") or "").split(",")
        if str(x).strip()
    ]
    if not original:
        raise ValueError(
            "--asr-devices 需要容器内可见多张卡，但未检测到 CUDA_VISIBLE_DEVICES；"
            "请用 --gpus '\"device=0,1,2\"'（或 -e CUDA_VISIBLE_DEVICES=0,1,2）启动容器"
        )
    ordered = compute_order(original, asr)
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(ordered)
    _ORDER_STATE = (original, ordered, asr)
    return _ORDER_STATE


def get_order_state() -> Optional[Tuple[List[str], List[str], List[str]]]:
    """返回 (原始可见卡, 重排后顺序, ASR 卡)；未启用重排时为 None。"""
    return _ORDER_STATE


def reset_order_state() -> None:
    """清空重排状态（测试用；不回写环境变量）。"""
    global _ORDER_STATE
    _ORDER_STATE = None


def self_test() -> None:
    """内置断言自测（纯标准库，无 GPU 环境可跑）。"""
    saved = os.environ.get("CUDA_VISIBLE_DEVICES")
    reset_order_state()
    try:
        # 解析
        assert parse_asr_devices([]) is None
        assert parse_asr_devices(["--asr-devices", "2"]) == ["2"]
        assert parse_asr_devices(["--asr-devices=2,3"]) == ["2", "3"]
        assert parse_asr_devices(["--asr-devices", "cuda:2, cuda:3"]) == ["2", "3"]
        assert parse_asr_devices(["--asr-devices", "off"]) is None
        try:
            parse_asr_devices(["--asr-devices", "2,2"])
        except ValueError:
            pass
        else:
            raise AssertionError("重复卡应抛 ValueError")

        # 顺序：ASR 在前、其余保序
        assert compute_order(["0", "1", "2"], ["2"]) == ["2", "0", "1"]
        assert compute_order(["0", "1", "2", "3"], ["2", "3"]) == ["2", "3", "0", "1"]
        assert compute_order(["0", "1", "2", "3"], ["3", "1"]) == ["3", "1", "0", "2"]
        try:
            compute_order(["0", "1"], ["2"])
        except ValueError:
            pass
        else:
            raise AssertionError("不存在的卡应抛 ValueError")

        # 扩展设备映射（原始编号 -> 新编号）
        assert remap_device("cuda:0", ["0", "1", "2"], ["2", "0", "1"]) == "cuda:1"
        assert remap_device("cuda:1", ["0", "1", "2"], ["2", "0", "1"]) == "cuda:2"
        assert remap_device("cuda:2", ["0", "1", "2"], ["2", "0", "1"]) == "cuda:0"
        assert remap_device("cuda:0", ["0", "1", "2", "3"], ["2", "3", "0", "1"]) == "cuda:2"
        assert remap_device("cuda:1", ["0", "1", "2", "3"], ["2", "3", "0", "1"]) == "cuda:3"
        assert remap_device("cpu", ["0", "1"], ["1", "0"]) == "cpu"
        assert remap_device("cuda", ["0", "1"], ["1", "0"]) == "cuda:1"
        assert remap_device(None, ["0"], ["0"]) is None
        try:
            remap_device("cuda:5", ["0", "1"], ["1", "0"])
        except ValueError:
            pass
        else:
            raise AssertionError("越界设备应抛 ValueError")

        # early apply：重写进程内 CUDA_VISIBLE_DEVICES
        os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2"
        state = apply_early_gpu_order(["--asr-devices", "2"])
        assert state == (["0", "1", "2"], ["2", "0", "1"], ["2"])
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "2,0,1"
        assert get_order_state() == state
        # 未传 --asr-devices：不改环境、状态仍为上次（真实启动不会重复调用）
        assert apply_early_gpu_order([]) is None
        # 未设置 CUDA_VISIBLE_DEVICES 时报清晰错误
        reset_order_state()
        del os.environ["CUDA_VISIBLE_DEVICES"]
        try:
            apply_early_gpu_order(["--asr-devices", "0"])
        except ValueError as exc:
            assert "CUDA_VISIBLE_DEVICES" in str(exc)
        else:
            raise AssertionError("无可见卡列表应抛 ValueError")
    finally:
        reset_order_state()
        if saved is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = saved


if __name__ == "__main__":
    self_test()
    print("gpu_order self_test ok")
