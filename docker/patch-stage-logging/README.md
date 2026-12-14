# patch-stage-logging：阶段日志 + 多设备缓存 + 对齐 CPU 合并 + 说话人 fp32（快速验证包）

已验证的内网过渡包，已随 `explore/ascend-310p` 入库（7 个源码副本镜像自提交 `3060bb8`）。
基于服务器上**已有镜像**替换 7 个文件，用于快速验证：

| # | 文件 | 修复 |
|---|---|---|
| 1 | `qwen_asr/service/middleware.py` | 阶段设备/耗时日志；多设备缓存回收；实时说话人状态 |
| 2 | `qwen_asr/service/ascend_app.py` | `qwen_asr` 包级日志 handler；`/health/detail` 设备与实时状态 |
| 3 | `qwen_asr/service/device.py` | `empty_cache(devices)` 跨设备逐个清理 |
| 4 | `qwen_asr/service/extensions.py` | 310P 分级提示（fp16 警告 / fp32 实验性）；实时状态函数 |
| 5 | `qwen_asr/inference/qwen3_speaker_diarizer.py` | 新增 `pyanet-fp32`：只搬 segmentation、保持 FP32、失败回退 |
| 6 | `qwen_asr/cli/serve.py` | `--diarizer-npu-ops` 增加 `pyanet-fp32` |
| 7 | `qwen_asr/core/transformers_backend/modeling_qwen3_asr.py` | 对齐器音频特征合并在 310P 走 CPU |

## 1. 关键结论

**对齐慢**：`IndexPutV2` AICPU fault → `rtStreamSynchronizeWithTimeout` 等约 90s 才返回，
该块退化为粗粒度时间戳。第 7 个文件把音频特征合并改到 CPU（毫秒级）。

**pyannote 上卡**：
- 910B：`nn.LSTM` 要 FP16 → 用 `pyanet-fp16`；
- 310P：`nn.LSTM` 要 **FP32**（实测 FP16 报 `ValueError: input must have the type torch.float32`）
  → 用新增的 `pyanet-fp32`（实验性），失败自动回退 CPU。

## 2. 包内容

```text
patch-stage-logging/
├── Dockerfile
├── README.md
└── qwen_asr/
    ├── service/{middleware,ascend_app,extensions,device}.py
    ├── inference/qwen3_speaker_diarizer.py
    ├── cli/serve.py
    └── core/transformers_backend/modeling_qwen3_asr.py
```

## 3. 构建

```bash
cd /root
unzip -o patch-stage-logging-310p.zip -d patch-stage-logging
cd patch-stage-logging

# 默认 BASE_IMAGE=qwen3-asr-offline:ascend-310p
docker build -f Dockerfile -t qwen3-asr-offline:ascend-310p-stagelog .
```

tag 不同：`--build-arg BASE_IMAGE=qwen3-asr-offline:ascend-310p-arm64`

成功日志：

```text
[patch] stage timing: segment
[patch] package logging handler
[patch] multi-device empty_cache
[patch] live diarizer state
[patch] aligner CPU merge
[patch] diarizer pyanet-fp32
[patch] serve pyanet-fp32
[patch] OK
```

## 4. 替换容器（必须 rm）

```bash
docker tag qwen3-asr-offline:ascend-310p-stagelog qwen3-asr-offline:ascend-310p
docker update --restart=no qwen3-asr
docker rm -f qwen3-asr
sh /root/start_sh/start_qwen3_asr.sh
```

## 5. 启动参数（分卡 + 实验性 fp32）

```bash
--device /dev/davinci4 --device /dev/davinci5 \
-e ASCEND_RT_VISIBLE_DEVICES=4,5 \
...
--aligner-device npu:1 \
--diarizer-device npu:1 \
--diarizer-npu-ops pyanet-fp32      # 实验；失败自动回退 cpu，可用 off 关闭
```

启动日志期望：

```text
说话人识别：segmentation 已搬至 npu:1（pyanet-fp32，保持 fp32（不包装 LSTM））；embedding/聚类保持 cpu
```

若出现：

```text
说话人识别 segmentation 在 NPU 上执行失败（...），已回退 cpu
```

说明 310P 仍不支持该路径，改回 `--diarizer-npu-ops off --diarizer-device cpu`。

## 6. 验证

```bash
docker logs -f qwen3-asr | grep -E "阶段耗时|阶段汇总|segmentation 已搬至|已回退"
curl -s http://127.0.0.1:8000/health/detail | python3 -m json.tool | grep -E "Device|NpuOps|role"
```

29s 音频通过标准：对齐 device 与耗时正常、说话人 segmentation 阶段低于 CPU、无 `507018`、
返回 `segments[]` 非粗粒度。

## 7. 常见问题

| 现象 | 原因 | 处理 |
|---|---|---|
| 仍无阶段日志 | 容器没换镜像 / 没发请求 | 核对 `docker inspect` Image ID；发一次 segment 请求 |
| 对齐仍 507018 | 该 die/镜像上其它 AICPU 算子 | 先 `--aligner-device cpu`，抓 `EE9999` 完整块看 `kernelName` |
| 说话人 fp32 也回退 | 310P 算子覆盖不足 | 保持 `--diarizer-npu-ops off` |
| 请求排队/显存误判 | 缓存未按设备回收 | 本包已修，确认重建 |

> 本目录为已验证的内网过渡包，正式修复以仓库 `explore/ascend-310p` 源码为准；
> 整包镜像重建后请删除本目录，避免副本与源码漂移。
