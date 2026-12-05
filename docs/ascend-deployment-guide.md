# Qwen3-ASR segment + 说话人识别服务 · 昇腾 NPU 部署手册

> 适用分支：`explore/ascend-npu-deployment`（Ascend-only）
> 目标硬件：**Ascend 910B（A2，64GB，BF16）** 与 **Atlas 300I Duo（310P，96GB=2×48GB，仅 FP16）**
> 推理栈：vLLM 0.23.0 + vLLM Ascend 0.23.0(.post1) + CANN 9.1.0（随镜像）
> 模型：Qwen3-ASR-1.7B（vLLM 原生模型）+ Qwen3-ForcedAligner-0.6B（transformers 后端）+ pyannote community-1
> 状态：代码与静态验证已完成；**标有「待真机验证」的项必须在目标机实测**

---

## 1. 镜像矩阵

| 目标 | 镜像 tag | 基座 | dtype | 单实例显存 | 分块 / 上下文 |
|---|---|---|---|---|---|
| 910B（A2） | `qwen3-asr-offline:ascend-910b` | `quay.io/ascend/vllm-ascend:v0.23.0.post1` | BF16 | 64GB | 180s / `max_model_len 8192` |
| 300I Duo（310P） | `qwen3-asr-offline:ascend-310p` | `quay.io/ascend/vllm-ascend:v0.23.0.post1-310p` | **FP16** | 48GB/die | 120s / `max_model_len 4096` |

300I Duo 整卡 96GB 为 **2×48GB 物理隔离**，单进程只能用一个 die；允许双实例时每个实例独占一个 die（见 §5）。
**待真机验证**：`npu-smi info` 实际显示的 die 数与单 die 容量。

---

## 2. 前提条件

| 项 | 要求 |
|---|---|
| 主机使能 | 与镜像 tag 匹配的 Ascend HDK 驱动；`npu-smi info` 正常 |
| CANN | 随镜像提供（v0.23 对应 CANN 9.1.0）；**不要**在容器内混装其它 CANN |
| Docker | ≥ 20.10；建议安装 Ascend Docker Runtime（默认 runtime=`ascend`） |
| 设备挂载 | 无 Runtime 时手动挂 `/dev/davinci0`、`/dev/davinci_manager`、`/dev/devmm_svm`、`/dev/hisi_hdc` 及 dcmi/npu-smi/driver 文件 |
| 磁盘 | ≥ 40GB（镜像 ~7GB + 模型 ~6.3GB + 运行余量） |
| 网络 | 离线运行，无要求（模型与 wheel 全部本地） |

A3（双 DIE）注意：`ASCEND_VISIBLE_DEVICES=0-1` 才等于 1 颗 NPU；本手册以 910B/310P 为主。

---

## 3. 构建镜像

构建上下文必须包含 `qwen_asr/` 与 `docker/wheels/`（仓库根目录直接构建即可）：

```bash
# 310P（300I Duo）
docker build -f docker/Dockerfile-qwen3-asr-ascend \
  --build-arg BASE_IMAGE=quay.io/ascend/vllm-ascend:v0.23.0.post1-310p \
  --build-arg TARGET=310p \
  -t qwen3-asr-offline:ascend-310p .

# 910B（A2）
docker build -f docker/Dockerfile-qwen3-asr-ascend \
  --build-arg BASE_IMAGE=quay.io/ascend/vllm-ascend:v0.23.0.post1 \
  --build-arg TARGET=910b \
  -t qwen3-asr-offline:ascend-910b .
```

- 构建前在基座镜像内确认 torch 版本：`docker run --rm --entrypoint pip3 <BASE_IMAGE> show torch`；
  torch 2.10 → `TORCHCODEC_VERSION=0.10.*`（默认），torch 2.11 → `--build-arg TORCHCODEC_VERSION=0.11.*`。
- 离线 wheel：先把依赖 wheel 放入 `docker/wheels/`，目录内有 `*.whl` 时构建自动走 `--no-index`；
  完整清单与下载方式见 `docs/ascend-offline-deployment.md`。
- 构建期校验：`pipeline.self_test()`、`device.self_test()`、`torchcodec`/`silero_vad` 加载、源码标记 grep；
  任一失败即构建失败。

**镜像内容判别**：

```bash
docker run --rm --entrypoint python3 qwen3-asr-offline:ascend-310p -c "
from qwen_asr.service.device import self_test; self_test()
from qwen_asr.service.pipeline import self_test as p; p()
import torchcodec, silero_vad, vllm
print('deps', torchcodec.__version__, vllm.__version__)
"
```

---

## 4. 启动服务

### 4.1 310P（300I Duo，单 die 48GB）

```bash
docker run -d --name qwen3-asr --restart unless-stopped \
  --shm-size=10g --net host \
  --device /dev/davinci0 --device /dev/davinci_manager \
  --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64 \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -e ASCEND_VISIBLE_DEVICES=0 \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -v /data/models:/models:ro \
  qwen3-asr-offline:ascend-310p \
  qwen-asr-serve /models/Qwen3-ASR-1.7B --served-model-name qwen3-asr \
    --host 0.0.0.0 --port 8000 \
    --forced-aligner /models/Qwen3-ForcedAligner-0.6B \
    --diarizer /models/pyannote-speaker-diarization-community-1 \
    --device-profile 310p \
    --gpu-memory-utilization 0.70 \
    --additional-config '{"ascend_compilation_config":{"fuse_norm_quant":false,"enable_npu_graph_ex":false}}' \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,4]}'
```

### 4.2 910B（A2，64GB）

```bash
docker run -d --name qwen3-asr --restart unless-stopped \
  --shm-size=1g --net host \
  --device /dev/davinci0 --device /dev/davinci_manager \
  --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64 \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -e ASCEND_VISIBLE_DEVICES=0 \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -v /data/models:/models:ro \
  qwen3-asr-offline:ascend-910b \
  qwen-asr-serve /models/Qwen3-ASR-1.7B --served-model-name qwen3-asr \
    --host 0.0.0.0 --port 8000 \
    --forced-aligner /models/Qwen3-ForcedAligner-0.6B \
    --diarizer /models/pyannote-speaker-diarization-community-1 \
    --device-profile 910b \
    --gpu-memory-utilization 0.70 \
    --enforce-eager
```

> `--max-model-len` / `--max-num-batched-tokens` / `--dtype` / 分块 / `max_tokens` 由
> `--device-profile` 自动注入（310P：4096/4096/float16/120s/512；910B：8192/8192/BF16/180s/4096）。
> 显式传同名列可覆盖自动注入值。`--gpu-memory-utilization` 在 vLLM Ascend 下控制 NPU 内存占比。

### 4.3 参数速查

| 参数 | 缺省 | 说明 |
|---|---|---|
| `--device-profile` | `auto` | `auto` 按 `npu-smi`/设备名识别 310P/910B；也可显式 `310p`/`910b`/`generic` |
| `--asr-chunk-seconds` | 档位值（120/180） | ASR 单块输入上限；310P 必须 ≤120s（4096 上下文） |
| `--align-chunk-seconds` | 档位值 | 对齐单块上限，硬上限 180s |
| `--max-asr-tokens` | 档位值（512/4096） | `SamplingParams.max_tokens`，必须给 prompt 留足上下文 |
| `--aligner-dtype` | `auto` | 310P→float16，910B→bfloat16 |
| `--audio-chunk-boundary` | `vad` | 分块边界：silero 语音停顿 / `energy` 旧能量法 |
| `--period-split-rule` | `smart` | ASCII 句点规则（小数/缩写/域名不切） |
| `--segment-split-mode` | `punctuation` | 标点优先；`hybrid` 加间隙/说话人变化 |
| `--aligner-device` / `--diarizer-device` | 跟随主设备 | 可设 `npu:1` / `cpu` |
| `--api-server-count` | 1 | >1 会被拒绝（每进程重复加载扩展，显存翻倍） |

---

## 5. 300I Duo 双实例（每实例独占一个 die）

整卡 96GB = 2×48GB，不可跨 die 共享；允许双实例时：

```bash
# 实例 A：die 0
docker run -d --name qwen3-asr-a --restart unless-stopped \
  --shm-size=10g --net host \
  --device /dev/davinci0 --device /dev/davinci_manager \
  --device /dev/devmm_svm --device /dev/hisi_hdc \
  -e ASCEND_VISIBLE_DEVICES=0 \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64 \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /data/models:/models:ro -p 8001:8000 \
  qwen3-asr-offline:ascend-310p \
  qwen-asr-serve /models/Qwen3-ASR-1.7B --served-model-name qwen3-asr \
    --host 0.0.0.0 --port 8000 \
    --forced-aligner /models/Qwen3-ForcedAligner-0.6B \
    --diarizer /models/pyannote-speaker-diarization-community-1 \
    --device-profile 310p --gpu-memory-utilization 0.70

# 实例 B：die 1（设备节点 davinci1，ASCEND_VISIBLE_DEVICES=1，端口 8002:8000）
```

要点：

- 两实例各自加载一份模型（fp16 约 3.4GB 权重 + KV），互不共享显存；
- 模型目录只读共享，不需要共享缓存；
- 每实例 `--max-concurrent-tasks` 建议 1~2，总并发按压测结果定；
- **待真机验证**：`/dev/davinci1` 是否存在、`npu-smi` 是否显示两个 die。

前置 nginx（负载均衡 + 长音频超时）：

```nginx
upstream qwen3_asr {
    server 127.0.0.1:8001;
    server 127.0.0.1:8002;
}
server {
    listen 8000;
    client_max_body_size 500m;
    proxy_read_timeout 900s;
    proxy_send_timeout 900s;
    location / {
        proxy_pass http://qwen3_asr;
        proxy_set_header Host $host;
    }
}
```

---

## 6. 验证清单

1. 容器内 `npu-smi info` 有设备；`python3 -c "import torch; print(torch.npu.is_available())"` 为 True（**待真机**）。
2. 启动日志出现：
   - `扩展注入方式：vLLM --middleware qwen_asr.service.ascend_app:QwenAsrMiddleware`
   - `设备档位 310p：... max_asr_tokens=512 ...`
   - `QwenAsrMiddleware 就绪`
3. `GET /health` 200；`GET /health/detail` 含 `deviceProfile`/`deviceVendor`/`asrChunkSeconds`。
4. 短音频冒烟：

```bash
curl -s -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -F "file=@/tmp/test.wav" -F "model=qwen3-asr" \
  -F "response_format=json" -F "timestamp_granularities[]=segment"
```

5. 日志出现 `音频分块 N 块（单块上限 120s）：VAD 停顿边界 a 个，能量法回退 b 个`。
6. 1h 音频端到端：无 OOM、无“max_tokens too large”、分块拼接无损。
7. 310P 双实例：两端口并发请求均 200，`npu-smi` 两个 die 均有用量。

**待真机验证**：算子覆盖（pyannote/CAM++）、单 die 容量、RTF、图模式稳定性。

---

## 7. 故障排查

| 症状 | 原因 | 处理 |
|---|---|---|
| 启动报 `ModuleNotFoundError: qwen_asr.service...` | 镜像内仍是旧版代码 | 重新构建；检查 `docker run ... grep -q QwenAsrMiddleware` |
| `--middleware` 报 import 失败 | 未通过 `qwen-asr-serve` 启动，缺少 `QWEN_ASR_EXT_CONFIG` | 用本手册命令；不要直接 `vllm serve` |
| `max_tokens`/上下文超限 | 310P 仍用 180s 块或 4096 输出 | `--device-profile 310p`；`--asr-chunk-seconds 120 --max-asr-tokens 512` |
| 启动 OOM | gmu 过高或 aligner/diarizer 抢显存 | gmu 0.70；先 `--aligner-device cpu --diarizer-device cpu`；或把扩展放另一个 die |
| `torchcodec` 报 `Could not load libtorchcodec` | torchcodec 与基座 torch 不配对 | 按 §3 核对 torch 版本并重设 `TORCHCODEC_VERSION` |
| `import vllm_ascend` 失败 | 镜像/驱动不匹配，或构建容器无设备 | 换官方基座；目标机 `npu-smi` 确认驱动 |
| VAD 日志 `能量法回退` 长期等于块数 | 窗口内无停顿或音频非人声 | 预期回退；检查音频与 silero 是否加载 |
| 启动报 `--api-server-count > 1` | 多进程会重复加载扩展 | 移除该参数；多实例用 §5 |
| 双实例只有一个 die 有显存占用 | `ASCEND_VISIBLE_DEVICES`/设备节点写错 | 实例 B 用 `=1` 与 `/dev/davinci1` |
| 扩展加载失败但无明确信息 | 某依赖缺失 | 容器内 `python3 -c "import pyannote.audio, torchcodec, silero_vad"` 逐个排查 |

---

## 8. 回滚与已知限制

- **回滚**：保留旧 CUDA 镜像/tag，或换回上一个 Ascend tag；本分支删除了 CUDA Dockerfile 与文档，CUDA 部署请切回 `main` / `feat/punct-split-diarization-tuning` 分支。
- **已知限制**：
  - 310P 仅 FP16，精度与 BF16 略有差异；`--dtype` 必须 float16。
  - 310P 上下文 4096，长音频依赖 120s 分块；不要调大 `max_model_len`（掩码显存按平方增长）。
  - vLLM 0.23 安全基线低于 0.24+；本方案面向内网离线，若对公网暴露需另做安全评估。
  - pyannote/CAM++ 在 310P 上的算子覆盖与 RTF、双实例显存隔离均为**待真机验证**项。
  - 昇腾分支使用 vLLM 原生 Qwen3-ASR；不再支持 vLLM 0.14 自定义模型后端与 CUDA 镜像。
