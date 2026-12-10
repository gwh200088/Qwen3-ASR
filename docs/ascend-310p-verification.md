# 310P 部署验证手册（镜像版本 / 对齐与说话人设备归属）

适用于 `explore/ascend-310p` 分支产出的**整包镜像**（`qwen3-asr-offline:ascend-310p-arm64`，
已包含 310P 的三项修复；`docker/patch-310p` 已过期，仅历史参考）。
目标：在不重启、不重跑业务的前提下，快速回答两个问题：

1. 容器里跑的是不是**最新构建**的镜像？
2. 强制对齐（aligner）与说话人识别（diarizer）分别跑在 **CPU 还是 NPU**？

---

## 0. 一条命令看全（推荐先跑）

```bash
docker exec qwen3-asr python3 -c "
import json,urllib.request
d=json.load(urllib.request.urlopen('http://127.0.0.1:8000/health/detail'))
print('profile =', d.get('deviceProfile'))
for x in d.get('devices', []):
    print(x)
"
```

判读：

| 输出 | 含义 |
|---|---|
| `{"device":"npu:0","role":"vllm+aligner"}` + `{"device":"cpu","role":"diarizer"}` | 对齐在 NPU，说话人在 CPU（310P 默认，符合预期） |
| `{"device":"npu:0","role":"vllm+aligner+diarizer"}` | 两者都在 NPU（说明传了 `--diarizer-npu-ops pyanet-fp16`） |
| 只有 `{"device":"npu:0","role":"vllm"}` | 扩展未启用（`--forced-aligner` / `--diarizer` 为空，或加载失败） |

> 注意：`--diarizer-npu-ops` 发生**运行期回退**时，`devices` 仍显示 `npu:0`，
> 需要用 §4 的日志关键字确认 `已回退 cpu`。

---

## 1. 确认镜像是最新的

```bash
# 1.1 容器当前使用的镜像
docker inspect qwen3-asr --format 'image={{.Config.Image}} id={{.Image}}'

# 1.2 镜像的构建时间与架构
docker image inspect qwen3-asr-offline:ascend-310p-arm64 \
  --format 'created={{.Created}} arch={{.Os}}/{{.Architecture}}'
```

> `org.qwen-asr.patch="310p-align-merge+diarizer-npu-ops"` 只存在于旧的
> `docker/patch-310p` 补丁镜像；整包镜像没有该标签，用下面的代码标记判断即可。

容器内确认代码标记（**三行都应为 1**）：

```bash
docker exec qwen3-asr sh -c '
P=$(python3 -c "import importlib.util as u;print(u.find_spec(\"qwen_asr\").submodule_search_locations[0])");
echo "npu_ops=$(grep -c \"diarizer-npu-ops\" $P/cli/serve.py)";
echo "seg_npu=$(grep -c \"_enable_segmentation_npu\" $P/inference/qwen3_speaker_diarizer.py)";
echo "merge=$(grep -c \"_merge_audio_features\" $P/core/transformers_backend/modeling_qwen3_asr.py)"
'
# npu_ops=1 / seg_npu=1 / merge=1
```

三行分别对应：`--diarizer-npu-ops` 开关、说话人 segmentation 上卡实现、对齐合并加固。

> 换了镜像但没生效？几乎都是**没有 `docker rm` 重建容器**——`docker restart` 不会切换镜像。

---

## 2. 确认启动参数

```bash
docker inspect qwen3-asr --format '{{json .Config.Cmd}}' | tr ',' '\n' | grep -iE "diarizer|aligner|npu-ops"
```

期望（310P 默认）：

```text
--forced-aligner /models/Qwen3-ForcedAligner-0.6B
--diarizer /models/pyannote-speaker-diarization-community-1
--aligner-device npu:0          # 显式或由主设备推断
# --diarizer-device 未传 → 310P 自动 cpu
```

尝试上卡时：

```text
--diarizer-npu-ops pyanet-fp16
--diarizer-device npu:0
```

> 只写 `--diarizer-device npu:0` 而**不带** `--diarizer-npu-ops` 时，走的是"整条 pyannote
> 管线搬 NPU"的旧路径，`segment` 请求会报 `ACL 507018`；310P 上要么保持默认（cpu），
> 要么加 `--diarizer-npu-ops pyanet-fp16`。

---

## 3. `/health/detail` 字段说明

| 字段 | 含义 |
|---|---|
| `deviceProfile` | `310p` / `910b` / `generic` |
| `devices[].device` | 设备串（`npu:0` / `cpu`） |
| `devices[].role` | `vllm` / `vllm+aligner` / `vllm+aligner+diarizer` |
| `devices[].deviceVendor` | `npu` / `cuda` / `cpu` |
| `degradedDevices` / `memoryQueryState` | 显存查询降级状态（调度器） |
| `alignerDtype` | `float16`（310P）/ `bfloat16`（910B） |

当前版本尚未暴露 `diarizerNpuOpsState`（`off/active/fallback`），该状态需看日志（§4）。

---

## 4. 日志关键字（设备与回退）

vLLM 初始化后可能过滤 `qwen_asr.*` 的 INFO；重启时加一个环境变量即可看到：

```bash
-e VLLM_CONFIGURE_LOGGING=0
```

然后：

```bash
docker logs qwen3-asr 2>&1 | grep -E "对齐器就绪|加载说话人识别扩展|segmentation 已搬至|已回退 cpu|音频特征合并|阶段耗时|阶段汇总"
```

| 日志 | 结论 |
|---|---|
| `对齐器就绪: ... 实测 device=npu:0 dtype=torch.float16` | 对齐器在 NPU |
| `加载说话人识别扩展: ... -> cpu` | 说话人在 CPU |
| `说话人识别：segmentation 已搬至 npu:0（pyanet-fp16，包装 N 个 LSTM）；embedding/聚类保持 cpu` | 说话人 segmentation 上卡成功 |
| `说话人识别 segmentation 在 NPU 上执行失败（...），已回退 cpu` | 上卡失败，自动回退 CPU（后续请求直接 CPU） |
| `音频特征合并在 CPU 执行（规避 310P 的 IndexPut AICPU fault）: device=npu:0` | 对齐合并兜底生效（每个设备只打一次） |

**每次请求的阶段设备与耗时**（segment 模式，ASR/对齐与说话人并行）：

| 日志 | 结论 |
|---|---|
| `segment 阶段耗时：ASR device=npu:0 分块=3 用时=1234 ms；对齐 device=npu:0 用时=567 ms` | ASR 与对齐各自的实际设备、分块数与耗时 |
| `segment 阶段耗时：说话人识别 device=cpu npu_ops=off state=off 用时=890 ms` | 说话人实际设备、开关与状态、耗时；`pyanet-fp16` 生效时显示 `npu:0(segmentation)+cpu(embedding/clustering)`，回退后显示 `cpu(fallback)` |
| `segment 阶段汇总：排队准入=12 ms；ASR+对齐与说话人并行；请求总耗时=3456 ms（device_profile=310p）` | 排队等待与请求总耗时 |
| `标准模式阶段耗时：ASR device=npu:0 分块=2 用时=2100 ms` | 标准转写（无时间戳）的 ASR 耗时 |

若这些行完全缺失：说明 `qwen_asr.*` 日志被过滤（不影响功能），按上面加环境变量重启。

---

## 5. 端到端验证（segment 请求）

```bash
curl -s -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -F "file=@/tmp/test.wav" -F "model=qwen3-asr" \
  -F "timestamp_granularities[]=segment" -F "response_format=json"
```

通过标准：

- HTTP 200，`segments[]` 非空，时间戳单调递增；
- 日志出现**一次** `音频特征合并在 CPU 执行 …`；
- **对齐器 / 说话人链路**不再出现 `ACL stream synchronize failed, error code:507018`；
- 若仍偶发 `EE9999 ... aicpu exception` / `IndexPutV2`：先确认请求是 200 且转写/时间戳正确
  ——这类告警还可能来自 **vLLM engine 自身**的音频合并（`vllm/model_executor/models/utils.py`
  的 `inputs_embeds[is_multimodal] = ...`，其进程内路径不受本仓补丁影响，属异步告警）；
  若转写错误或请求 500，则需按 §6 继续排查。

> 普通转写（不带 `timestamp_granularities[]=segment`）不会触发对齐/说话人链路，
> 不能用来验证扩展。

---

## 6. 常见问题

| 现象 | 原因 | 处理 |
|---|---|---|
| `/health/detail` 只有 `vllm` | 扩展未启用或加载失败 | 检查启动参数 `--forced-aligner` / `--diarizer`；加 `VLLM_CONFIGURE_LOGGING=0` 看加载日志 |
| 换了镜像但行为没变（`npu_ops=0 / seg_npu=0 / merge=0`） | 容器仍在跑旧镜像（没 `rm` 重建，或镜像没 tag 到启动脚本用的名字） | `docker tag` 到脚本使用的 tag 后 `docker update --restart=no && docker rm -f qwen3-asr`，再用原脚本重建 |
| 只传 `--diarizer-device npu:0`，segment 报 `ACL 507018` | 未开启 `--diarizer-npu-ops`，走整条管线搬移 | 加 `--diarizer-npu-ops pyanet-fp16`，或改回 `--diarizer-device cpu` |
| `devices` 显示 diarizer 在 npu:0，但每次请求慢且日志有回退 | LSTM FP16 在 310P 不支持 | 保持 `--diarizer-npu-ops off`（默认）或显式 `--diarizer-device cpu` |
| 仍出现 `IndexPutV2`/`E39999` | 要么走了设备合并，要么旧镜像 | 确认 §1 的三个 grep 命中；确认 `QWEN_ASR_ALIGNER_MERGE_ON_CPU` 未被设为 `0` |
| 日志中文乱码 | 容器 locale/终端编码不一致 | 只影响显示；以 `docker logs` 原始输出或 `/health/detail` 为准 |

---

## 7. 相关文档

- 部署与参数：`docs/ascend-deployment-guide.md`（§4.4 310P 专属默认、§4.4.1 说话人上卡开关）
- 快速补丁包：`docker/patch-310p/README.md`
- 可行性结论：`docs/ascend-npu-feasibility.md`（§0.2 第 7 条）
