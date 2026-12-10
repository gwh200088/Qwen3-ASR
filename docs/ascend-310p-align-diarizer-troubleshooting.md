# 310P 对齐/说话人问题排查与执行手册

适用场景：310P（Atlas 300I Duo）分卡部署后，**ASR 正常、对齐器在 NPU 上超时、说话人 CPU 很慢**。
本文按"先稳定、再定位、最后优化"给出可直接执行的命令与判读标准。

---

## 0. 当前症状（2026-12-10 日志，29s 音频）

| 阶段 | 实测 | 判断 |
|---|---|---|
| ASR（npu:0） | 2452 ms | 正常 |
| 对齐（npu:1） | **35732 ms**，随后 `ACL stream synchronize failed, error code:507018` | **异常**：等 AICPU 异常超时，不是算力 |
| 说话人（cpu） | **122748 ms** | **异常**：29s 音频正常应在 5~10s |
| 请求总耗时 | 122770 ms | 被说话人拖慢 |

同一条请求里还有：

```text
[W1210 11:24:01] EE9999: Inner Error!
EE9999 ... reason=aicpu exception
DEVICE[1] ... error code=0x2a (function copy_between_host_and_device)
WARNING 对齐 batch 异常，块 [0] 走粗粒度兜底: ACL stream synchronize failed, error code:507018
INFO: "POST /v1/audio/transcriptions HTTP/1.1" 200 OK
```

> 注意：200 OK 不代表对齐正常——失败块已退化为"整块一个时间段"的粗粒度时间戳，精度不可信。

---

## 1. 第一步：抓完整异常块（最关键，5 分钟）

当前日志被截断，没有 `kernelName`，无法判断是哪个算子。

```bash
docker logs qwen3-asr 2>&1 | grep -B3 -A20 "EE9999" | head -60
```

把含 `kernelName=...` 的行记下来，按下表判读：

| kernelName | 含义 | 处理 |
|---|---|---|
| `IndexPutV2` | 掩码写回（`masked_scatter`/`index_put_`） | 确认 CPU 合并是否生效（见 §2）；未生效则继续修复，期间对齐先用 CPU |
| `Scatter` / `GatherV2` / 其它 | 新的 310P 不支持/回退算子 | 记录算子名，反馈后逐个绕开或对齐放 CPU |
| 没有 kernelName | 异常块被 CANN 截断 | 先按 §3 把对齐切 CPU，保证业务可用 |

---

## 2. 第二步：确认镜像里修复实际存在

```bash
docker exec qwen3-asr sh -c '
P=$(python3 -c "import importlib.util as u;print(u.find_spec(\"qwen_asr\").submodule_search_locations[0])");
echo "merge=$(grep -c _merge_audio_features $P/core/transformers_backend/modeling_qwen3_asr.py)";
echo "cache=$(grep -c "def empty_cache" $P/service/device.py)";
echo "state=$(grep -c diarizer_npu_ops_state $P/service/extensions.py)";
echo "handler=$(grep -c _ensure_package_logging $P/service/ascend_app.py)"'
```

期望四项都 ≥1。`merge=0` 说明镜像不是最新补丁包，重走 §5 的构建步骤。

再看日志里是否出现过 CPU 合并：

```bash
docker logs qwen3-asr 2>&1 | grep -a "IndexPut AICPU fault"
```

- 有 → CPU 合并已执行，`507018` 来自其它算子（回到 §1 的 kernelName）；
- 没有 → fault 发生在合并之前（音频编码器阶段），CPU 合并帮不上，直接按 §3 把对齐放 CPU。

---

## 3. 第三步：先把链路跑稳定（P0，立即可做）

修改启动参数：

```bash
--aligner-device cpu \
--diarizer-device cpu \
--diarizer-npu-ops off
```

- 29s 音频对齐 CPU 预期 **2~4s**，时间戳正确；
- 说话人仍 CPU，先解决慢的问题（§4）。

重建容器（`restart` 不生效）：

```bash
docker update --restart=no qwen3-asr && docker rm -f qwen3-asr
sh /root/start_sh/start_qwen3_asr.sh
```

验证一次 segment 请求：

```bash
docker logs -f qwen3-asr | grep -aE "阶段耗时|阶段汇总"
# 期望：对齐 device=cpu 且 <5000 ms；不再出现 507018
```

---

## 4. 第四步：定位说话人 CPU 为什么慢（P1）

29s 音频跑 122s 不符合常理，优先怀疑 CPU 线程/配额。

### 4.1 采集

```bash
docker exec qwen3-asr python3 -c "
import torch, os
print('torch_threads', torch.get_num_threads())
print('cpu_count', os.cpu_count())
print('omp', os.environ.get('OMP_NUM_THREADS'))"

docker stats --no-stream qwen3-asr
cat /sys/fs/cgroup/cpu.max 2>/dev/null
nproc
```

### 4.2 判读与处置

| 现象 | 处理 |
|---|---|
| `torch_threads` = 1 或很小 | 启动加 `-e OMP_NUM_THREADS=8`（或与容器配额一致），重建后复测 |
| `cpu.max` 配额很低（如 `200000 1000000` 即 0.2 核） | 提高容器 CPU 配额（`--cpus`/cpuset），或换空闲机器 |
| 宿主机负载高 | `top`/`npu-smi` 确认没有其它抢 CPU 的任务 |
| 线程/配额都正常仍 >60s | 用 §4.3 分段计时，定位是 segmentation、embedding 还是聚类慢 |

### 4.3 分段计时（可选）

```bash
docker exec qwen3-asr python3 - <<'PY'
import time, torch, soundfile as sf
from qwen_asr.inference.qwen3_speaker_diarizer import SpeakerDiarizer
# 用一段 29s 测试音频替换路径
wav, sr = sf.read("/tmp/test.wav", dtype="float32")
t0 = time.perf_counter()
d = SpeakerDiarizer.from_pretrained("/models/pyannote-speaker-diarization-community-1", device="cpu")
print("load", round(time.perf_counter()-t0, 1), "s")
t0 = time.perf_counter()
r = d.diarize((wav, sr))
print("diarize", round(time.perf_counter()-t0, 1), "s", len(r[0].segments) if r else 0)
PY
```

---

## 5. 第五步：对齐回到 NPU 的后续验证（P2，可选）

只有在 §3 稳定、§1 已拿到 kernelName 后再做。

1. 若 kernelName 是 `IndexPutV2`：确认 `_merge_audio_features` 生效（日志有 `IndexPut AICPU fault` 字样），但仍报错则说明还有第二处掩码写回，需按堆栈继续定位；
2. 若 kernelName 是其它算子：记录并反馈，暂不强行上卡；
3. 重新上卡时只改一项：

```bash
--aligner-device npu:1 --diarizer-device cpu
```

4. 通过标准（29s 音频）：

| 指标 | 期望 |
|---|---|
| 对齐耗时 | < 3000 ms |
| 日志 | 不出现 `EE9999` / `507018` |
| 返回 | `segments[]` 正常，时间戳不是整段粗粒度 |
| `/health/detail` | `alignerDevice=npu:1`、`diarizerDevice=cpu` |

---

## 6. 构建/更新补丁镜像（如需重打）

```bash
cd /root
unzip -o patch-stage-logging-310p.zip -d patch-stage-logging
cd patch-stage-logging
docker build -f Dockerfile -t qwen3-asr-offline:ascend-310p-stagelog .
docker tag qwen3-asr-offline:ascend-310p-stagelog qwen3-asr-offline:ascend-310p
docker update --restart=no qwen3-asr && docker rm -f qwen3-asr
sh /root/start_sh/start_qwen3_asr.sh
```

构建日志应出现 8 行 `[patch]`（stage timing/summary/standard、package logging、multi-device empty_cache、live diarizer state、aligner CPU merge、OK）。

---

## 7. 结果回传模板

排查后把下面几项发回即可继续定位：

```text
1) kernelName = ?
2) merge/cache/state/handler = ?/?/?/?
3) 日志中是否出现 "IndexPut AICPU fault" = 是/否
4) torch_threads=?, cpu_count=?, OMP=?, cpu.max=?
5) 切 CPU 后：对齐耗时 = ? ms，是否仍出现 507018 = 是/否
6) 说话人 CPU 耗时 = ? ms（29s 音频）
```

---

## 8. 结论速查

- **对齐慢 ≠ NPU 算力差**：35s 是 `507018` 超时；稳定方案是先 `--aligner-device cpu`。
- **pyannote 上 310P**：`pyanet-fp16` 不可用（310P 的 `nn.LSTM` 要求 FP32，实测 FP16 输入直接 `ValueError`）；新增的 `pyanet-fp32`（只搬 segmentation、保持 FP32、不装 LSTM 包装）可做实验性验证，默认仍建议 `off`。
- **说话人 122s 异常**：优先查 `torch_threads`/`OMP_NUM_THREADS`/cgroup 配额，正常应 5~10s。
- **200 OK 不代表对齐成功**：失败块会退化为粗粒度时间戳，必须看 `阶段耗时` 与 `507018`。
