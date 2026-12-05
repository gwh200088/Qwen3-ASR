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
设备显存感知任务调度器（Ascend NPU / CUDA 通用）。

用于管控对齐（aligner）与说话人识别（diarizer）阶段的任务并发与排队，
避免长音频并发任务打爆显存（OOM）。核心机制（见 spec「显存预算方案（按设备）」）：

- 全局单一 FIFO 队列：队首任务一次性检查其涉及的全部加速器设备
  （``npu:N`` / ``cuda:N``），任一设备空闲显存不足则继续等待
  （队首阻塞换取公平与无死锁）；
- 按设备准入：任务瞬态显存需求按设备拆分（同设备求和），CPU 设备
  不参与显存检查（退化为纯并发数限制）；
- **不再无限等待**：显存查询连续失败超过 ``unknown_memory_grace`` 次的设备
  降级为"未纳管"（跳过显存检查、仅保留并发上限，只告警一次；查询恢复后
  自动重新纳管）；队列非空时启动惰性周期重查，保证外部释放显存后能自动
  放行；排队超过 ``admission_timeout_sec`` 抛 ``SchedulerAdmissionTimeout``
  （由调用方映射为 503），彻底消除"请求永久挂起且无日志"；
- 许可异常安全：``slot()`` 的 yield 处于 try/finally 中，任务任意阶段
  异常或取消均必然释放许可；
- 设备/显存查询统一走 ``qwen_asr.service.device``：torch 延迟 import，
  无 torch 环境下本模块可正常导入与单测。
"""

import asyncio
import collections
import contextlib
import dataclasses
import logging
import math
import time
from typing import Any, AsyncIterator, Deque, Dict, Optional

from .device import device_index, device_vendor, mem_get_info, normalize_device

logger = logging.getLogger(__name__)

__all__ = [
    "GpuScheduler",
    "SchedulerAdmissionTimeout",
    "normalize_device",
    "device_index",
    "get_device_free_mb",
    "get_device_total_mb",
    "estimate_align_mb",
    "estimate_diar_mb",
    "estimate_task_need_mb",
]


class SchedulerAdmissionTimeout(RuntimeError):
    """排队等待超过 ``admission_timeout_sec``（消息含设备、需求与实测空闲）。"""


# ---------------------------------------------------------------------------
# 设备工具（normalize_device / device_index 由 .device 重导出，保持旧调用方兼容）
# ---------------------------------------------------------------------------


def get_device_free_mb(name: Optional[str]) -> Optional[int]:
    """返回设备空闲显存（MB）；cpu 设备或查询失败返回 ``None``（不抛异常）。"""
    info = mem_get_info(name)
    return None if info is None else info[0] // (1024 * 1024)


def get_device_total_mb(name: Optional[str]) -> Optional[int]:
    """返回设备总显存（MB）；cpu 设备或查询失败返回 ``None``（不抛异常）。"""
    info = mem_get_info(name)
    return None if info is None else info[1] // (1024 * 1024)


# ---------------------------------------------------------------------------
# 瞬态显存预估（不含常驻权重——权重启动加载后已从设备空闲显存中扣除）
# ---------------------------------------------------------------------------


def estimate_align_mb(
    align_batch_size: int,
    base_mb: int = 512,
    per_batch_mb: int = 256,
) -> int:
    """对齐阶段瞬态显存预估（MB）：``base_mb`` 固定工作余量 + ``per_batch_mb`` × batch。

    默认 512 + 256×batch 是 GPU 经验值；昇腾实测后可用
    ``--align-mem-base-mb`` / ``--align-mem-per-batch-mb`` 覆盖，无需改代码。
    """
    return int(base_mb) + int(per_batch_mb) * int(align_batch_size)


def estimate_diar_mb(
    audio_seconds: float,
    base_mb: int = 256,
    per_sec_mb: float = 0.0625,
) -> int:
    """说话人识别瞬态显存预估（MB）：``base_mb`` 工作区 + ``per_sec_mb`` × 音频时长。

    默认 256 + 0.0625MB/s 是 GPU 经验值；昇腾实测后可用
    ``--diar-mem-base-mb`` / ``--diar-mem-per-sec-mb`` 覆盖。
    """
    return int(base_mb) + math.ceil(float(per_sec_mb) * float(audio_seconds))


def estimate_task_need_mb(
    align_batch_size: int,
    audio_seconds: float,
    aligner_device: Optional[str],
    diarizer_device: Optional[str],
    *,
    align_base_mb: int = 512,
    align_per_batch_mb: int = 256,
    diar_base_mb: int = 256,
    diar_per_sec_mb: float = 0.0625,
) -> Dict[str, int]:
    """按设备拆分单任务瞬态显存需求（MB）。

    对齐侧需求记在 aligner 设备、说话人侧记在 diarizer 设备；
    两者为同一设备时求和；cpu 设备不入表（不参与显存准入）。
    关键字参数用于昇腾实测后的标定覆盖（默认值与历史行为一致）。
    """
    need: Dict[str, int] = {}
    aligner = normalize_device(aligner_device)
    diarizer = normalize_device(diarizer_device)
    if device_index(aligner) is not None:
        need[aligner] = need.get(aligner, 0) + estimate_align_mb(
            align_batch_size, base_mb=align_base_mb, per_batch_mb=align_per_batch_mb
        )
    if device_index(diarizer) is not None:
        need[diarizer] = need.get(diarizer, 0) + estimate_diar_mb(
            audio_seconds, base_mb=diar_base_mb, per_sec_mb=diar_per_sec_mb
        )
    return need


# ---------------------------------------------------------------------------
# 调度器
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _Ticket:
    """排队凭证：按设备的瞬态显存需求 + 放行 Future + 是否已获许可。"""

    need_mb_by_device: Dict[str, int]
    future: Optional["asyncio.Future"] = None
    admitted: bool = False
    enqueued_at: float = 0.0


class GpuScheduler:
    """设备显存感知任务调度器（全局 FIFO + 按设备显存准入 + 并发上限）。

    放行条件（须同时满足）：
    1. 运行任务数 < ``max_concurrent_tasks``；
    2. 队首任务需求表中的每个加速器设备实测空闲显存
       >= 该设备需求 + ``gpu_reserve_mb``。

    健壮性（昇腾实测前的不确定项）：

    - 显存查询失败（``None``）连续达到 ``unknown_memory_grace`` 次的设备降级为
      "未纳管"：跳过显存检查、仅保留并发上限，只告警一次；后续查询恢复时自动
      重新纳管（避免瞬时故障导致永久降级）；
    - 队列非空时启动惰性周期重查（``recheck_interval_sec``），保证显存被外部
      释放后能自动放行，而不必等下一次入队/释放事件；
    - 排队超过 ``admission_timeout_sec`` 抛 :class:`SchedulerAdmissionTimeout`
      （调用方映射为 503），不再出现"请求永久挂起且无日志"。

    cpu 设备不参与显存检查（纯并发数限制）；只放行队首、队首不满足即停止，
    保证 FIFO 公平与无死锁。
    """

    def __init__(
        self,
        max_concurrent_tasks: int = 2,
        gpu_reserve_mb: int = 1024,
        devices: Optional[Dict[str, str]] = None,
        admission_timeout_sec: float = 600.0,
        recheck_interval_sec: float = 2.0,
        unknown_memory_grace: int = 3,
    ) -> None:
        self._max_concurrent_tasks = int(max_concurrent_tasks)
        self._gpu_reserve_mb = int(gpu_reserve_mb)
        self._admission_timeout_sec = float(admission_timeout_sec)
        self._recheck_interval_sec = float(recheck_interval_sec)
        self._unknown_memory_grace = max(1, int(unknown_memory_grace))
        # 设备名 -> 角色描述（用于 stats 展示），如 {"npu:0": "vllm+aligner+diarizer"}
        self._devices: Dict[str, str] = {
            normalize_device(name): role for name, role in (devices or {}).items()
        }
        # 全局 FIFO 等待队列
        self._queue: Deque[_Ticket] = collections.deque()
        self._running: int = 0
        # 惰性创建：允许在无事件循环时构造调度器并同步单测 _try_admit
        self._cond: Optional[asyncio.Condition] = None
        # 显存查询状态：连续失败次数 / 已降级设备 / 最近一次阻塞原因
        self._unknown_failures: Dict[str, int] = {}
        self._degraded_devices: set = set()
        self._last_block: Dict[str, Dict[str, Any]] = {}
        self._recheck_task: Optional["asyncio.Task"] = None

    # -- 内部工具 -----------------------------------------------------------

    def _get_cond(self) -> asyncio.Condition:
        """惰性获取 asyncio.Condition（首次调用须处于事件循环内）。"""
        if self._cond is None:
            self._cond = asyncio.Condition()
        return self._cond

    def _mark_degraded(self, device: str) -> None:
        """把设备标记为"未纳管"（跳过显存检查，仅并发上限），只告警一次。"""
        if device in self._degraded_devices:
            return
        self._degraded_devices.add(device)
        logger.warning(
            "设备 %s 显存查询连续失败 %d 次：降级为仅并发数限制（跳过显存准入）；"
            "查询恢复后自动重新纳管。建议确认 torch.npu.mem_get_info 可用，"
            "或把扩展模型放到 cpu / 独立设备（--aligner-device / --diarizer-device）。",
            device,
            self._unknown_memory_grace,
        )

    def _unmark_degraded(self, device: str) -> None:
        """显存查询恢复：重新纳管该设备（只记一次 INFO）。"""
        if device not in self._degraded_devices:
            return
        self._degraded_devices.discard(device)
        self._unknown_failures[device] = 0
        logger.info("设备 %s 显存查询已恢复，重新纳入显存准入", device)

    def _record_block(self, device: str, need_mb: int, free_mb: Optional[int]) -> None:
        """记录最近一次阻塞原因（供超时错误消息与 stats 展示）。"""
        self._last_block[device] = {
            "needMb": int(need_mb),
            "freeMb": None if free_mb is None else int(free_mb),
            "requiredMb": int(need_mb) + self._gpu_reserve_mb,
        }

    def _device_admissible(self, device: str, need_mb: int) -> bool:
        """单个设备的显存准入判定（含未知显存降级与恢复）。"""
        free_mb = get_device_free_mb(device)
        if free_mb is None:
            if device in self._degraded_devices:
                return True  # 已降级：不再阻塞（并发上限仍是安全上界）
            fails = self._unknown_failures.get(device, 0) + 1
            self._unknown_failures[device] = fails
            if fails >= self._unknown_memory_grace:
                self._mark_degraded(device)
                return True
            self._record_block(device, need_mb, None)
            return False
        if device in self._degraded_devices:
            self._unmark_degraded(device)
        self._unknown_failures[device] = 0
        if free_mb < int(need_mb) + self._gpu_reserve_mb:
            self._record_block(device, need_mb, free_mb)
            return False
        return True

    def _try_admit(self) -> None:
        """尝试放行队首任务（纯同步逻辑，便于脱离 asyncio 单测）。

        只放行队首：队首不满足（并发已满 / 任一加速器设备空闲不足）即停止检查，
        保证 FIFO 公平与无死锁；未知显存设备按 ``unknown_memory_grace`` 降级。
        """
        while self._queue:
            ticket = self._queue[0]
            if self._running >= self._max_concurrent_tasks:
                return
            # 队首一次性检查其涉及的全部加速器设备
            for device, need_mb in ticket.need_mb_by_device.items():
                if device_index(device) is None:
                    continue  # cpu 设备不参与显存检查
                if not self._device_admissible(device, need_mb):
                    return  # 显存不足（或查询失败未达降级阈值）：等待重查
            self._queue.popleft()
            self._running += 1
            ticket.admitted = True
            if ticket.future is not None and not ticket.future.done():
                ticket.future.set_result(None)

    def _ensure_recheck(self) -> None:
        """队列非空时启动惰性周期重查任务（无事件循环时静默跳过）。"""
        if self._recheck_interval_sec <= 0 or not self._queue:
            return
        task = self._recheck_task
        if task is not None and not task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:  # 同步单测场景：无事件循环
            return
        self._recheck_task = loop.create_task(self._recheck_loop())

    async def _recheck_loop(self) -> None:
        """周期性重查显存，保证外部释放后能自动放行（队列空即退出）。"""
        try:
            while True:
                await asyncio.sleep(self._recheck_interval_sec)
                async with self._get_cond():
                    if not self._queue:
                        return
                    self._try_admit()
                    if not self._queue:
                        return
        except asyncio.CancelledError:  # pragma: no cover - 仅在关闭时取消
            raise

    def _timeout_message(self, ticket: _Ticket) -> str:
        """构造排队超时错误消息（设备、需求、实测空闲与降级建议）。"""
        details = []
        for device, need_mb in ticket.need_mb_by_device.items():
            block = self._last_block.get(device) or {}
            free_text = (
                "未知（显存查询失败）"
                if block.get("freeMb") is None
                else f"{block.get('freeMb')}MB"
            )
            details.append(
                f"{device} 需求 {int(need_mb)}MB + 余量 {self._gpu_reserve_mb}MB，"
                f"实测空闲 {free_text}"
            )
        detail_text = "；".join(details) if details else "无加速器设备需求"
        return (
            f"排队等待超过 {self._admission_timeout_sec:.0f}s 未获得显存准入：{detail_text}。"
            f"建议：1) 调低 vLLM 显存预分配比例（--gpu-memory-utilization）；"
            f"2) 将对齐/说话人模型迁移到 cpu 或独立设备；"
            f"3) 调大 --scheduler-admission-timeout 或 --max-concurrent-tasks。"
        )


    # -- 核心接口 -----------------------------------------------------------

    @contextlib.asynccontextmanager
    async def slot(self, need_mb_by_device: Dict[str, int]) -> AsyncIterator[_Ticket]:
        """获取调度许可的异步上下文管理器（异常安全：许可必然释放）。

        ``need_mb_by_device`` 为按设备拆分的瞬态显存需求（MB），
        通常由 :func:`estimate_task_need_mb` 生成；cpu 设备可不入表。
        """
        ticket = await self._acquire(need_mb_by_device)
        try:
            yield ticket
        finally:
            await self._release(ticket)

    async def _acquire(self, need_mb_by_device: Dict[str, int]) -> _Ticket:
        """入队并等待放行；超时抛 ``SchedulerAdmissionTimeout``，取消时安全清理。"""
        need = {
            normalize_device(device): int(mb)
            for device, mb in (need_mb_by_device or {}).items()
        }
        ticket = _Ticket(
            need_mb_by_device=need,
            future=asyncio.get_running_loop().create_future(),
            enqueued_at=time.monotonic(),
        )
        async with self._get_cond():
            self._queue.append(ticket)
            self._try_admit()  # 入队后立即尝试放行
            if not ticket.admitted:
                self._ensure_recheck()  # 队首在等显存：启动周期重查
        if ticket.admitted:
            return ticket
        try:
            if self._admission_timeout_sec > 0:
                # shield：超时不取消 ticket.future，统一由 _abort_wait 清理排队位/许可
                await asyncio.wait_for(
                    asyncio.shield(ticket.future),
                    timeout=self._admission_timeout_sec,
                )
            else:
                await ticket.future
        except asyncio.TimeoutError:
            # 超时：先清理排队位（若恰好已放行则释放许可），再抛可读错误
            await self._abort_wait(ticket)
            raise SchedulerAdmissionTimeout(self._timeout_message(ticket)) from None
        except asyncio.CancelledError:
            # 等待许可期间被取消（如客户端断连）：
            # 未放行 -> 移出队列并唤醒队首；已放行 -> 释放许可
            await self._abort_wait(ticket)
            raise
        return ticket

    async def _abort_wait(self, ticket: _Ticket) -> None:
        """处理等待放行期间被取消/超时的 ticket（清理状态并唤醒后继）。"""
        async with self._get_cond():
            if ticket.admitted:
                ticket.admitted = False
                self._running -= 1
            else:
                try:
                    self._queue.remove(ticket)
                except ValueError:
                    pass
            self._try_admit()
            self._ensure_recheck()

    async def _release(self, ticket: _Ticket) -> None:
        """释放许可（slot 的 finally 必然调用），并唤醒队首重新准入。

        等待方 await 各自 ticket.future（非 cond.wait），放行由 _try_admit 的
        future.set_result 完成，Condition 仅作队列/计数操作的互斥锁使用。
        """
        async with self._get_cond():
            if ticket.admitted:
                ticket.admitted = False
                self._running -= 1
            self._try_admit()
            self._ensure_recheck()

    # -- 启动校验与状态 -----------------------------------------------------

    def start_up_validate(self, min_need_mb_by_device: Dict[str, int]) -> None:
        """启动校验：任一加速器设备空闲 < 最小需求 + reserve 时抛 RuntimeError。

        用于扩展模型加载后快速失败，避免带病进入"必然死锁"状态；
        查询失败的设备同样视为不满足。cpu 设备不做显存校验。
        """
        for device, min_need_mb in (min_need_mb_by_device or {}).items():
            name = normalize_device(device)
            if device_index(name) is None:
                continue
            min_need_mb = int(min_need_mb)
            free_mb = get_device_free_mb(name)
            required_mb = min_need_mb + self._gpu_reserve_mb
            if free_mb is None or free_mb < required_mb:
                free_text = (
                    "未知（mem_get_info 查询失败）" if free_mb is None else f"{free_mb}MB"
                )
                vendor = device_vendor(name)
                raise RuntimeError(
                    f"设备显存预算启动校验失败：{name}（{vendor}）实测空闲 {free_text}，"
                    f"小于该设备最小瞬态需求 {min_need_mb}MB + 安全余量 "
                    f"gpu_reserve_mb {self._gpu_reserve_mb}MB（合计 {required_mb}MB）。"
                    f"建议：1) 调低 vLLM 显存预分配比例（如 "
                    f"--gpu-memory-utilization 0.55）为扩展模型腾出显存；"
                    f"或 2) 将对齐/说话人模型迁移到独立设备，例如："
                    f"--aligner-device {vendor}:1 --diarizer-device {vendor}:1"
                )

    def stats(self) -> Dict[str, Any]:
        """调度状态快照（供 /health/detail 等展示；cpu 设备 free/total 为 null）。"""
        devices = []
        for name, role in self._devices.items():
            is_accel = device_index(name) is not None
            devices.append(
                {
                    "device": name,
                    "role": role,
                    "deviceVendor": device_vendor(name),
                    "freeVramMb": get_device_free_mb(name) if is_accel else None,
                    "totalVramMb": get_device_total_mb(name) if is_accel else None,
                    "memoryQueryFailures": int(self._unknown_failures.get(name, 0)),
                    "degraded": name in self._degraded_devices,
                }
            )
        oldest_age = 0.0
        if self._queue:
            oldest_age = max(0.0, time.monotonic() - float(self._queue[0].enqueued_at or 0.0))
        return {
            "runningTasks": self._running,
            "queuedTasks": len(self._queue),
            "queuedOldestAgeSec": round(oldest_age, 3),
            "maxConcurrentTasks": self._max_concurrent_tasks,
            "gpuReserveMb": self._gpu_reserve_mb,
            "admissionTimeoutSec": self._admission_timeout_sec,
            "recheckIntervalSec": self._recheck_interval_sec,
            "unknownMemoryGrace": self._unknown_memory_grace,
            "degradedDevices": sorted(self._degraded_devices),
            "memoryQueryState": {
                name: {
                    "consecutiveFailures": int(self._unknown_failures.get(name, 0)),
                    "degraded": name in self._degraded_devices,
                }
                for name in sorted(self._devices)
                if device_index(name) is not None
            },
            "lastBlock": dict(self._last_block),
            "devices": devices,
        }
