# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
"""调度器准入加固单测：未知显存降级、周期重查、排队超时与 stats 字段。

运行：``python -m unittest tests.test_scheduler_admission -v``
"""

import asyncio
import unittest
from unittest import mock

from qwen_asr.service import scheduler as sched


class SyncAdmissionTest(unittest.TestCase):
    """纯同步逻辑（_try_admit / stats / estimate 覆盖）。"""

    def _scheduler(self, **kwargs):
        params = dict(
            max_concurrent_tasks=1,
            gpu_reserve_mb=0,
            devices={"npu:0": "aligner"},
            unknown_memory_grace=2,
            admission_timeout_sec=5.0,
            recheck_interval_sec=0.0,
        )
        params.update(kwargs)
        return sched.GpuScheduler(**params)

    def _ticket(self, need_mb=100, device="npu:0"):
        return sched._Ticket(need_mb_by_device={device: need_mb})

    def test_unknown_memory_blocks_until_grace_then_degrades(self):
        s = self._scheduler()
        ticket = self._ticket()
        s._queue.append(ticket)
        with mock.patch.object(sched, "get_device_free_mb", return_value=None):
            s._try_admit()
            self.assertFalse(ticket.admitted, "未达降级阈值前必须继续等待")
            self.assertEqual(s._running, 0)
            s._try_admit()
        self.assertTrue(ticket.admitted, "达到 grace 后应降级放行（仅并发限制）")
        self.assertEqual(s._running, 1)
        stats = s.stats()
        self.assertIn("npu:0", stats["degradedDevices"])
        self.assertTrue(stats["memoryQueryState"]["npu:0"]["degraded"])

    def test_degraded_device_recovers_when_query_works_again(self):
        s = self._scheduler()
        ticket = self._ticket()
        s._queue.append(ticket)
        with mock.patch.object(sched, "get_device_free_mb", return_value=None):
            s._try_admit()
            s._try_admit()
        self.assertTrue(ticket.admitted)
        self.assertIn("npu:0", s.stats()["degradedDevices"])

        # 查询恢复 + 显存充足：新任务应重新纳入显存准入并放行
        s._running = 0
        ticket2 = self._ticket()
        s._queue.append(ticket2)
        with mock.patch.object(sched, "get_device_free_mb", return_value=8192):
            s._try_admit()
        self.assertTrue(ticket2.admitted)
        self.assertEqual(s.stats()["degradedDevices"], [])

    def test_insufficient_memory_blocks_then_admits_after_release(self):
        s = self._scheduler()
        ticket = self._ticket(need_mb=1000)
        s._queue.append(ticket)
        with mock.patch.object(sched, "get_device_free_mb", return_value=100):
            s._try_admit()
        self.assertFalse(ticket.admitted)
        self.assertEqual(s.stats()["lastBlock"]["npu:0"]["freeMb"], 100)

        with mock.patch.object(sched, "get_device_free_mb", return_value=4096):
            s._try_admit()
        self.assertTrue(ticket.admitted)

    def test_cpu_device_skips_memory_check(self):
        s = self._scheduler(devices={"cpu": "aligner"})
        ticket = self._ticket(device="cpu")
        s._queue.append(ticket)
        with mock.patch.object(sched, "get_device_free_mb", return_value=None):
            s._try_admit()
        self.assertTrue(ticket.admitted, "cpu 设备不参与显存准入")

    def test_stats_exposes_observability_fields(self):
        s = self._scheduler()
        ticket = self._ticket()
        s._queue.append(ticket)
        with mock.patch.object(sched, "get_device_free_mb", return_value=0):
            s._try_admit()
        stats = s.stats()
        for key in (
            "queuedOldestAgeSec",
            "admissionTimeoutSec",
            "recheckIntervalSec",
            "unknownMemoryGrace",
            "degradedDevices",
            "memoryQueryState",
            "lastBlock",
        ):
            self.assertIn(key, stats)
        self.assertGreaterEqual(stats["queuedOldestAgeSec"], 0.0)

    def test_estimate_overrides(self):
        self.assertEqual(sched.estimate_align_mb(4), 512 + 256 * 4)
        self.assertEqual(
            sched.estimate_align_mb(4, base_mb=100, per_batch_mb=10), 100 + 10 * 4
        )
        self.assertEqual(sched.estimate_diar_mb(30), 256 + 2)
        self.assertEqual(
            sched.estimate_diar_mb(30, base_mb=64, per_sec_mb=0.5), 64 + 15
        )
        need = sched.estimate_task_need_mb(
            2,
            60,
            "npu:0",
            "npu:0",
            align_base_mb=100,
            align_per_batch_mb=50,
            diar_base_mb=64,
            diar_per_sec_mb=0.5,
        )
        self.assertEqual(need, {"npu:0": 100 + 50 * 2 + 64 + 30})

    def test_estimate_cpu_device_not_budgeted(self):
        self.assertEqual(sched.estimate_task_need_mb(4, 30, "cpu", "cpu"), {})


class AsyncAdmissionTest(unittest.IsolatedAsyncioTestCase):
    """事件循环内行为：排队超时、周期重查自动放行、许可释放。"""

    async def test_admission_timeout_raises_and_cleans_queue(self):
        s = sched.GpuScheduler(
            max_concurrent_tasks=1,
            gpu_reserve_mb=0,
            devices={"npu:0": "aligner"},
            admission_timeout_sec=0.1,
            recheck_interval_sec=0.02,
            unknown_memory_grace=99,
        )
        with mock.patch.object(sched, "get_device_free_mb", return_value=0):
            with self.assertRaises(sched.SchedulerAdmissionTimeout) as ctx:
                async with s.slot({"npu:0": 4096}):
                    self.fail("显存不足时不应进入临界区")
        self.assertIn("npu:0", str(ctx.exception))
        self.assertEqual(len(s._queue), 0, "超时后必须清理排队位")
        self.assertEqual(s._running, 0, "超时后不得泄漏许可")

    async def test_recheck_admits_after_external_release(self):
        s = sched.GpuScheduler(
            max_concurrent_tasks=1,
            gpu_reserve_mb=0,
            devices={"npu:0": "aligner"},
            admission_timeout_sec=3.0,
            recheck_interval_sec=0.02,
            unknown_memory_grace=99,
        )
        state = {"free": 0}

        def _free(_device):
            return state["free"]

        async def _release_soon():
            await asyncio.sleep(0.06)
            state["free"] = 8192

        with mock.patch.object(sched, "get_device_free_mb", side_effect=_free):
            releaser = asyncio.create_task(_release_soon())
            async with s.slot({"npu:0": 1024}):
                self.assertEqual(s._running, 1)
            await releaser
        self.assertEqual(len(s._queue), 0)
        self.assertEqual(s._running, 0)

    async def test_release_allows_next_task(self):
        s = sched.GpuScheduler(
            max_concurrent_tasks=1,
            gpu_reserve_mb=0,
            devices={"npu:0": "aligner"},
            admission_timeout_sec=2.0,
            recheck_interval_sec=0.02,
        )
        with mock.patch.object(sched, "get_device_free_mb", return_value=8192):
            async with s.slot({"npu:0": 1024}):
                self.assertEqual(s._running, 1)
            self.assertEqual(s._running, 0)
            async with s.slot({"npu:0": 1024}):
                self.assertEqual(s._running, 1)

    async def test_timeout_disabled_when_zero(self):
        s = sched.GpuScheduler(
            max_concurrent_tasks=1,
            gpu_reserve_mb=0,
            devices={"npu:0": "aligner"},
            admission_timeout_sec=0.0,
            recheck_interval_sec=0.02,
        )
        with mock.patch.object(sched, "get_device_free_mb", return_value=8192):
            async with s.slot({"npu:0": 512}):
                self.assertEqual(s._running, 1)


if __name__ == "__main__":
    unittest.main()
