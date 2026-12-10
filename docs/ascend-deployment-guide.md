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
  任一失败即构建失败。构建容器通常没有 CANN 驱动，校验步骤会临时设置
  `TORCH_DEVICE_BACKEND_AUTOLOAD=0` 避免 `import torch` 自动加载 `torch_npu` 失败
  （该变量只在构建期生效，不写入镜像，运行时仍正常加载 torch_npu）；`vllm` / `vllm_ascend`
  的导入在构建期只打印版本、失败仅告警。
- **基座版本护栏**（`docker/ascend_constraints.py`）：构建先快照基座关键包并生成 pip constraints，
  所有安装命令带 `-c`，安装后复核——`torch` / `torchaudio` / `torchvision` / `transformers` /
  `tokenizers` / `torch_npu` / `triton` 任一漂移即构建失败。**numpy 只划区间 `>=2.0,<2.4`**
  （下界：pyannote-core 6.x / contourpy 1.4 要求 `numpy>=2.0`，基座是 1.26.4；上界：基座
  `mistral-common 1.11.7` 要求 `numpy<2.4`、`numba 0.67` 要求 `<2.6`；vllm / vllm-ascend /
  torch_npu 对 numpy 无版本约束）。实测装到 `2.3.5`；若放开不管，pip 会装 2.5.x 并使
  `pip3 check` 报 mistral-common 冲突。
  实测教训：不加护栏时 pyannote 依赖链会把 torch 升到 2.15.0、numpy 升到 2.5.5、拉入 triton 3.9.0，
  直接破坏 torch_npu 与 vLLM Ascend。
- **不要降级 transformers**：vllm-ascend 0.23.0.post1 硬钉 `transformers==5.5.4`（基座自带）；
  本仓 transformers 后端已加 4.x/5.x 兼容封装（`check_model_inputs`、配置类 `get_text_config`）。
- **空 triton 目录**：310P 基座 `site-packages/triton` 只有空目录（无 `.py`），会让 `torch._dynamo`
  导入时 `triton.language.dtype` 报 AttributeError，进而 `transformers` / vLLM 全部无法导入；
  构建期会在"目录内无任何 `.py`"时删除它（真实 triton 安装不会被误删）。
- 构建期会用 `docker/npu_stub`（torch_npu 桩，仅本阶段 PYTHONPATH）验证本仓后端在基座自带
  transformers 版本下可导入。

成功日志应包含：

```text
[guard] OK 基座关键依赖未被改动
[deps] 移除空的 triton 命名空间目录: /usr/local/python3.12.13/lib/python3.12/site-packages/triton
[verify] torch 2.10.0+cpu
[verify] torchcodec 0.10.0            # x86_64；aarch64 打印 WARNING 并跳过（见 §3.1）
[verify] backend import ok on transformers 5.5.4 | config Qwen3ASRConfig
[verify] pyannote.audio 4.0.7
[verify] vllm 0.23.0
[verify] OK
```

**镜像内容判别**：

```bash
# 架构必须与目标主机一致（arm64 主机要求 linux/arm64）
docker image inspect qwen3-asr-offline:ascend-310p --format '{{.Os}}/{{.Architecture}}'
docker run --rm --entrypoint python3 qwen3-asr-offline:ascend-310p -c "
from qwen_asr.service.device import self_test; self_test()
from qwen_asr.service.pipeline import self_test as p; p()
import vllm, silero_vad
print('deps', vllm.__version__)
"
```

**镜像已包含的 310P 修复（2026-12-09 起）**：

| 修复 | 镜像内标记 |
|---|---|
| `--middleware` 点号入口（vLLM 按最后一个 `.` 拆分） | `MIDDLEWARE_TARGET = "qwen_asr.service.ascend_app.QwenAsrMiddleware"` |
| 对齐器音频特征合并在 310P 走 CPU（一次性日志 + 失败回退 + dtype/device 一致） | `_merge_audio_features` / `_merge_audio_on_cpu` |
| 310P diarizer 默认 CPU（未显式指定 `--diarizer-device` 时） | `resolve_extension_devices` |
| `--diarizer-npu-ops {off,pyanet-fp16}`：只搬 segmentation + LSTM FP16 包装 + 失败自动回退 | `_enable_segmentation_npu` |

```bash
docker run --rm --entrypoint sh qwen3-asr-offline:ascend-310p -c '
P=$(python3 -c "import importlib.util as u;print(u.find_spec(\"qwen_asr\").submodule_search_locations[0])");
echo "npu_ops=$(grep -c \"diarizer-npu-ops\" $P/cli/serve.py)";
echo "seg_npu=$(grep -c \"_enable_segmentation_npu\" $P/inference/qwen3_speaker_diarizer.py)";
echo "merge=$(grep -c \"_merge_audio_features\" $P/core/transformers_backend/modeling_qwen3_asr.py)"
'
# 三行都应为 1
```

> 整包镜像已包含上述修复，**不再需要** `docker/patch-310p`（该目录仅作历史参考）。
> 部署后的验证步骤见 `docs/ascend-310p-verification.md`。

---

## 3.1 架构必须与主机匹配（x86 镜像不能跑在 arm64 主机）

基座 `quay.io/ascend/vllm-ascend:v0.23.0.post1-310p` 是**多架构**镜像（`linux/amd64` + `linux/arm64`），
但本项目构建出的镜像只包含**构建机器那一种架构**。把 x86 上构建的镜像拷到 Kunpeng / arm64
服务器上启动，会看到：

```text
WARNING: The requested image's platform (linux/amd64) does not match the detected host platform (linux/arm64/v8)
qwen-asr-serve: exec format error
```

`exec format error` 表示内核无法执行 x86 的 ELF——不是依赖缺失，也不是启动脚本写错。

**做法（二选一）**：

```bash
# A. 在 arm64 主机上本地构建（推荐；离线做法见离线手册 4.1b）
#    310P
docker pull --platform linux/arm64 quay.io/ascend/vllm-ascend:v0.23.0.post1-310p
docker build -f docker/Dockerfile-qwen3-asr-ascend \
  --build-arg BASE_IMAGE=quay.io/ascend/vllm-ascend:v0.23.0.post1-310p \
  --build-arg TARGET=310p -t qwen3-asr-offline:ascend-310p .
#    910B
docker pull --platform linux/arm64 quay.io/ascend/vllm-ascend:v0.23.0.post1
docker build -f docker/Dockerfile-qwen3-asr-ascend \
  --build-arg BASE_IMAGE=quay.io/ascend/vllm-ascend:v0.23.0.post1 \
  --build-arg TARGET=910b -t qwen3-asr-offline:ascend-910b .

# B. 在 x86 上交叉构建 arm64（需要 buildx + QEMU，慢）
docker run --privileged --rm tonistiigi/binfmt --install arm64
#    310P
docker buildx build --platform linux/arm64 -f docker/Dockerfile-qwen3-asr-ascend \
  --build-arg BASE_IMAGE=quay.io/ascend/vllm-ascend:v0.23.0.post1-310p \
  --build-arg TARGET=310p -t qwen3-asr-offline:ascend-310p --load .
#    910B
docker buildx build --platform linux/arm64 -f docker/Dockerfile-qwen3-asr-ascend \
  --build-arg BASE_IMAGE=quay.io/ascend/vllm-ascend:v0.23.0.post1 \
  --build-arg TARGET=910b -t qwen3-asr-offline:ascend-910b --load .
```

> **不要**在 arm64 主机上用 `--platform linux/amd64` 硬跑：需要 qemu-user 模拟 x86，
> 推理性能不可用，且 Ascend 驱动/算子路径不受支持。

**aarch64 上的 torchcodec**：`torchcodec` 0.10 没有 aarch64 wheel，0.11+ 面向 torch 2.11 ABI
（基座是 torch 2.10），装上也是导入即失败。因此 Dockerfile 在 `uname -m = aarch64` 时
**自动跳过 torchcodec**，并把 pyannote 改为 `pyannote.audio --no-deps` + 显式依赖列表
（pyannote 4.x 的 `torchcodec>=0.7` 是硬声明，但其 `core/io.py` 对该依赖是 try/except 降级）。
服务侧解码只用 `soundfile`/`librosa`，给 pyannote 传的是**内存 waveform 字典**，不触发
torchcodec 的音频 IO，功能不受影响（构建日志会有 `[verify] WARNING: torchcodec 不可用...`）。

---

## 3.2 构建产物导出与服务器加载（跨机/离线交付）

`docker save` 只会导出**当前本机架构**的那一份，所以导出前先核对：

```bash
docker image inspect qwen3-asr-offline:ascend-910b --format '{{.Os}}/{{.Architecture}}'
# 目标为 Kunpeng/arm64 时必须输出 linux/arm64
```

导出（Linux，边压边存）：

```bash
docker save qwen3-asr-offline:ascend-910b | gzip > ascend-910b-arm64.tar.gz
# 310P 同理：ascend-310p-arm64.tar.gz
```

Windows 构建机（`docker save` 不支持管道，分两步）：

```powershell
docker save -o _ascend-910b-arm64.tar qwen3-asr-offline:ascend-910b
tar -czf ascend-910b-arm64.tar.gz -C . _ascend-910b-arm64.tar
Remove-Item _ascend-910b-arm64.tar
```

服务器侧加载与校验：

```bash
gunzip -c /root/ascend-910b-arm64.tar.gz | docker load
docker image inspect qwen3-asr-offline:ascend-910b --format '{{.Os}}/{{.Architecture}}'  # linux/arm64
# 启动脚本里写的是 ascend-910b 时无需改名；否则：
# docker tag qwen3-asr-offline:ascend-910b-arm64 qwen3-asr-offline:ascend-910b
```

> 镜像内已固化的内容：vLLM Ascend 基座、torch_npu、transformers、aligner/pyannote/silero 依赖、
> `qwen-asr-serve` 入口。服务器只需 Ascend 驱动/固件（`/usr/local/Ascend/driver`、`npu-smi`、
> `/dev/davinci*`）与模型目录，**不需要**再联网装 Python 包。

---

## 4. 启动服务

> 下面的模型路径以容器内 `/models` 的**实际目录名**为准。不同环境可能是
> `Qwen3-ASR-1.7B` 或 `Qwen3-asr-1.7B` 等大小写差异，`--forced-aligner` /
> `--diarizer` 同理；路径写错会直接报“模型目录不存在”。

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
| `--aligner-dtype` | `auto` | 310P→float16，910B→bfloat16；**设备为 cpu 时强制 float32** |
| `--aligner-attn` | `sdpa` | 对齐器注意力实现（`sdpa`/`eager`/`auto`）。显式指定可避免 checkpoint config 预置 `flash_attention_2` 时在 NPU 上直接失败 |
| `--asr-prompt-mode` | `auto` | ASR prompt：`repo`（仓库 chat template）/ `vllm`（vLLM 原生最小模板，每段音频恰好一个音频占位符）/ `auto`（先 repo，失败回退 vllm 重试一次） |
| `--scheduler-admission-timeout` | `600` | segment 排队等待显存准入的超时（秒，0=不超时）；超时返回 **503**，不再永久挂起 |
| `--scheduler-recheck-interval` | `2.0` | 队列非空时的显存周期重查间隔（秒，0=关闭）；保证外部释放显存后自动放行 |
| `--scheduler-unknown-memory-grace` | `3` | 显存查询连续失败多少次后把该设备降级为"仅并发数限制"（只告警一次，查询恢复后自动重新纳管） |
| `--align-mem-base-mb` / `--align-mem-per-batch-mb` | `512` / `256` | 对齐阶段瞬态显存预估标定（缺省为 GPU 经验值，昇腾实测后可覆盖） |
| `--diar-mem-base-mb` / `--diar-mem-per-sec-mb` | `256` / `0.0625` | 说话人识别瞬态显存预估标定 |
| `--audio-chunk-boundary` | `vad` | 分块边界：silero 语音停顿 / `energy` 旧能量法 |
| `--period-split-rule` | `smart` | ASCII 句点规则（小数/缩写/域名不切） |
| `--segment-split-mode` | `punctuation` | 标点优先；`hybrid` 加间隙/说话人变化 |
| `--aligner-device` / `--diarizer-device` | 跟随主设备 | 可设 `npu:1` / `cpu`；传 `auto` 会被归一为主设备（等价于不传），但底层 `SpeakerDiarizer.from_pretrained(device="auto")` 会抛错，服务侧已归一 |
| `--diarizer-npu-ops` | `off` | `off` / `pyanet-fp16`：只把 segmentation 搬到 NPU 并给 LSTM 打 FP16 输入包装，embedding/聚类留 CPU；失败自动回退 CPU。开启且未指定 `--diarizer-device` 时默认主设备 |
| `--api-server-count` | 1 | >1 会被拒绝（每进程重复加载扩展，显存翻倍） |

### 4.4 310P 专属默认与已知限制

310P（Atlas 300I Duo）与 910B 共用一套代码，差异由 `device_profile=310p` 与下列默认行为表达：

| 行为 | 310P 默认 | 说明 |
|---|---|---|
| `--diarizer-device` 未显式指定 | **cpu** | 310P 的 `nn.LSTM` 要求 **FP32** 输入（实测 `ValueError: input must have the type torch.float32, got type torch.float16`），而 `pyanet-fp16` 是 910B 经验（LSTM 要 FP16），310P 上开启只会回退 CPU；显式 `npu:0` 仍按用户意图执行并打 WARNING |
| 对齐器音频特征合并 | **CPU 合并** | 310P 上 `masked_scatter`/`index_put` 回退 AICPU 并报 `IndexPutV2 aicpu exception`（异步 E39999，请求表面成功但对齐结果不可信）；合并张量约十几 MB，CPU 往返开销可忽略。可用环境变量 `QWEN_ASR_ALIGNER_MERGE_ON_CPU=1/0` 强制开关，`auto`（默认）仅在 310P 上开启 |
| `--aligner-dtype` | `float16` | 310P 仅支持 FP16 |
| `--max-model-len` / `--max-num-batched-tokens` | `4096` | 310P 官方上下文上限 |
| triton-ascend | 不安装 | 310P 不支持；基座里的空 `triton` 目录会被构建期删除 |
| `npugraph_ex` | 不支持 | vllm-ascend 自动关闭，无需手工配置 |

#### 4.4.1 说话人识别尝试上卡（`--diarizer-npu-ops`）

默认 `off`（整条 pyannote 管线跟随 `--diarizer-device`）。两种上卡模式都只把
**segmentation** 搬到 NPU；**embedding（含 CAM++）与 PLU/VBx 聚类留在 CPU**，不调用
`pipeline.to()`；搬移或前向失败自动回退 CPU 并重试一次（`diarizer_npu_ops_state=fallback`，
只告警一次）。

| 模式 | LSTM 处理 | 适用 |
|---|---|---|
| `pyanet-fp16` | 安装 FP16 输入包装（fp16 进、fp32 出） | **910B**（社区验证：5s 音频分割 0.464s→0.017s，相对误差 0.247%） |
| `pyanet-fp32` | 不包装，权重/输入保持 FP32 | **310P**（实验性；310P 的 LSTM 实测要求 FP32，fp16 会 `ValueError`） |

910B：

```bash
--diarizer-npu-ops pyanet-fp16 --diarizer-device npu:0
```

310P（实验性，需真机验证算子与精度）：

```bash
--diarizer-npu-ops pyanet-fp32 --diarizer-device npu:1
```

启动日志：

```text
pyanet-fp16 → 说话人识别：segmentation 已搬至 npu:0（pyanet-fp16，包装 N 个 LSTM）；embedding/聚类保持 cpu
pyanet-fp32 → 说话人识别：segmentation 已搬至 npu:1（pyanet-fp32，保持 fp32（不包装 LSTM））；embedding/聚类保持 cpu
```

失败时：

```text
说话人识别 segmentation 在 NPU 上执行失败（...），已回退 cpu；...
```

**310P 通过标准（29s 音频）**：segmentation 阶段耗时低于 CPU、说话人数/边界与 CPU 一致、
无 `507018`；不达标保持 `--diarizer-npu-ops off`。310P 的 FP32 算力弱于 FP16，上卡不保证更快。

启动时建议显式固定这两项，日志与 `/health/detail` 的 `devices[].role` 可直接确认落卡：

```bash
--aligner-device npu:0 \
--diarizer-device cpu
```

> 与 910B 的关系：310P 专属调整在分支 `explore/ascend-310p` 上维护，通用修复仍落在
> `explore/ascend-npu-deployment` 并向 310P 分支 cherry-pick，避免两边漂移。
>
> 部署后的验证方法（镜像是否最新、对齐/说话人落在 CPU 还是 NPU、日志关键字）见
> `docs/ascend-310p-verification.md`。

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
   - `扩展注入方式：vLLM --middleware qwen_asr.service.ascend_app.QwenAsrMiddleware`（**点号分隔**；vLLM 0.23 按最后一个 `.` 拆分模块与属性，`module:Class` 会报 `AttributeError`）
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

### 6.1 适配加固后的必测项（真机）

本轮加固后，以下几项**只能**在真机确认（静态阶段已验证逻辑与参数传递）：

| # | 必测项 | 期望 | 不通过时的处置 |
|---|---|---|---|
| 1 | ASR prompt 契约 | `auto` 模式下 repo 模板直接成功；若日志出现 `ASR 生成失败（prompt=primary…）回退备用 prompt` 并随后成功，说明必须用 `--asr-prompt-mode vllm` | 固定 `--asr-prompt-mode vllm`；仍失败则核对 vLLM 0.23 `Qwen3ASRMultiModalProcessor` 的占位符要求 |
| 2 | 对齐器加载路径 | 日志 `对齐器就绪: …（加载路径 device_map；实测 device=npu:0 dtype=torch.float16）` | 出现 `加载路径 manual_to` 说明 `device_map="npu:0"` 不被 accelerate/torch_npu 接受（已保留 dtype/attn，可用）；仍失败用 `--aligner-device cpu` |
| 3 | 对齐器注意力 | 无 `flash_attention_2` 相关报错 | 显式 `--aligner-attn eager` |
| 4 | 说话人识别上卡 | `pipeline.to(npu:0)` 成功且结果与 CPU 一致 | 报错会给出中文提示（含 `--diarizer-device cpu` 降级建议）；先 CPU 跑通再上卡 |
| 5 | CAM++（若启用） | 特征在 CPU 计算、模型在 NPU 前向，结果与全 CPU 一致 | 保持 `--diarizer-embedding wespeaker` 或 `--diarizer-device cpu` |
| 6 | 调度准入 | `/health/detail` 的 `degradedDevices` 为空；并发压测无 503 | 出现降级说明 `torch.npu.mem_get_info` 不可用或 free 语义异常 → 用 `--align-mem-*`/`--diar-mem-*` 标定或扩展放 CPU；出现 503 按 §7 处理 |
| 7 | 档位一致性 | 启动日志无 `serve 阶段解析的设备档位为 … 但扩展加载时探测为 …` 告警 | 显式传 `--device-profile 310p|910b` 与 `--aligner-device/--diarizer-device` |
| 8 | fp16 精度 | 310P 上对齐时间戳与 fp32（`--aligner-dtype float32`）差异可接受 | 差异过大时对齐器改 `--aligner-dtype float32`（显存增加）或放 CPU |

### 6.2 降级路径（按代价从低到高）

| 场景 | 降级手段 | 影响 |
|---|---|---|
| ASR prompt 不匹配 | `--asr-prompt-mode vllm`（或保持 `auto` 自动回退） | 仅 prompt 模板变化，输出语义不变 |
| 显存准入异常 | 调度器自动降级（`degradedDevices` 可见）+ `--scheduler-admission-timeout` 兜底 503 | 失去显存准入保护，仅并发上限 |
| 对齐器/说话人算子不支持 | `--aligner-device cpu` / `--diarizer-device cpu` | 速度下降，显存压力消失；结果不变 |
| 对齐器 attn 不支持 | `--aligner-attn eager` | 略慢 |
| 分块边界异常 | `--audio-chunk-boundary energy` | 回到上一代能量法边界 |
| 单扩展不可用 | `--forced-aligner ""` 或 `--diarizer ""` | segment 模式不可用（需两者），标准模式正常 |
| 排队过久 | 调大 `--max-concurrent-tasks` / `--scheduler-admission-timeout`，或降 `--gpu-memory-utilization` | 并发与显存权衡 |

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
| segment 请求返回 503，消息含 `排队等待超过 Ns 未获得显存准入` | 排队超时（显存长期不足或查询失败） | 看 `/health/detail` 的 `lastBlock` / `degradedDevices`；降 `--gpu-memory-utilization`、扩展放 CPU、调大 `--max-concurrent-tasks` 或 `--scheduler-admission-timeout` |
| 日志 `设备 npu:0 显存查询连续失败 N 次：降级为仅并发数限制` | `torch.npu.mem_get_info` 不可用或异常 | 服务仍可用（仅并发上限）；确认 torch_npu 版本；需要严格准入时把扩展放 CPU（不参与显存检查） |
| 日志 `ASR 生成失败（prompt=primary…），回退备用 prompt 重试一次` | 仓库 chat template 与 vLLM 0.23 原生占位符契约不一致 | 回退成功即可继续；长期固定 `--asr-prompt-mode vllm` |
| 请求报 `ASR prompt 中音频占位符 … 出现 N 次（期望 1 次）` | prompt 模板缺/多音频占位符 | `--asr-prompt-mode vllm`（`auto` 会自动回退一次） |
| 对齐器日志 `加载路径 manual_to` | `device_map="npu:0"` 未被 accelerate/torch_npu 接受 | 已保留 dtype/attn 并手动 `.to(device)`，通常可用；若仍失败用 `--aligner-device cpu` |
| 对齐器加载/前向报 `flash_attention_2` 相关错误 | checkpoint config 预置 FA2 | `--aligner-attn sdpa`（默认）或 `eager` |
| 启动日志 `serve 阶段解析的设备档位为 X，但扩展加载时探测为 Y` | serve 阶段早于 vLLM 平台插件初始化，探测偏保守 | 显式 `--device-profile 310p|910b` 与 `--aligner-device/--diarizer-device` |
| 说话人搬移失败（中文 RuntimeError，含 `--diarizer-device cpu` 建议） | torch_npu 未注册设备 / pyannote-torchaudio 内部 CUDA 假设 / 算子不支持 | 先 `--diarizer-device cpu` 跑通；确认容器已挂载 NPU 设备 |
| CAM++ 报 `不支持的设备参数 'auto'` | 传了未归一的设备串 | 传明确设备（`cpu` / `npu:0`）；`auto` 需经 `normalize_device` 归一（服务侧已归一） |
| 构建报 `ResolutionImpossible`（`pyannote-core ... numpy>=2.0` vs `numpy==1.26.4`） | 给 numpy 加了约束 | 不要约束 numpy（护栏已排除 numpy，仅守护 torch 家族与 transformers） |
| 构建/运行报 `libtorchcodec_core4.so: undefined symbol` | pip 把 torch 升级了（torch_npu/vLLM Ascend 被破坏） | 用带护栏的 Dockerfile 重建；确认日志有 `[guard] OK 基座关键依赖未被改动` |
| `import transformers` / `import vllm` 报 `module 'triton' has no attribute 'language'` | 基座空 triton 目录未移除 | 重新构建（构建期会移除空目录）；勿手工安装 PyPI `triton` |
| 报 `check_model_inputs() missing 1 required positional argument: 'func'` 或 `Could not import module 'GenerationMixin'` | 镜像内是未加 4.x/5.x 兼容封装的旧源码 | 重新构建；`docker run --rm --entrypoint grep <image> -c "_check_model_inputs" .../modeling_qwen3_asr.py` 应 ≥1 |
| 报 `'Qwen3ASRConfig' object has no attribute 'thinker_config'` | 同上（配置类未加 5.x 初始化期防御） | 重新构建 |
| `WARNING: ... platform (linux/amd64) does not match the detected host platform (linux/arm64/v8)` + `qwen-asr-serve: exec format error` | 镜像架构与主机不一致（x86 镜像跑在 arm64） | 在目标架构构建：arm64 主机 `docker pull --platform linux/arm64` 后本地 `docker build`；或 x86 上 `docker buildx --platform linux/arm64`（见 §3.1） |
| aarch64 构建报 `No matching distribution found for torchcodec==0.10.*` | 旧 Dockerfile 在 ARM 上仍装 torchcodec | 用当前 Dockerfile（aarch64 分支自动跳过 torchcodec，见 §3.1） |
| aarch64 运行期有 `torchcodec is not installed correctly ... use audio preloaded as a waveform dictionary` 警告 | ARM 上无兼容 torchcodec，属预期降级 | 无需处理；服务走内存 waveform + soundfile/librosa 解码 |

---

## 8. 回滚与已知限制

- **回滚**：保留旧 CUDA 镜像/tag，或换回上一个 Ascend tag；本分支删除了 CUDA Dockerfile 与文档，CUDA 部署请切回 `main` / `feat/punct-split-diarization-tuning` 分支。
- **已知限制**：
  - 310P 仅 FP16，精度与 BF16 略有差异；`--dtype` 必须 float16。
  - 310P 上下文 4096，长音频依赖 120s 分块；不要调大 `max_model_len`（掩码显存按平方增长）。
  - vLLM 0.23 安全基线低于 0.24+；本方案面向内网离线，若对公网暴露需另做安全评估。
  - pyannote/CAM++ 在 310P 上的算子覆盖与 RTF、双实例显存隔离均为**待真机验证**项。
  - 昇腾分支使用 vLLM 原生 Qwen3-ASR；不再支持 vLLM 0.14 自定义模型后端与 CUDA 镜像。
  - 调度器"未知显存降级"是**安全上界而非精确准入**：降级后仅保留并发上限，理论上仍可能 OOM（建议配合 `--gpu-memory-utilization` 留余量）。
  - ASR prompt 的 `vllm` 模式是按 vLLM 0.23 原生契约构造的**最小模板**；若模型 chat template 与之差异较大，转写质量可能略低于 `repo` 模式（真机对比后再固定）。
  - 显存预估常量（`--align-mem-*` / `--diar-mem-*`）仍是 GPU 经验值，昇腾实测后需标定。
  - `finetuning/qwen3_asr_sft.py` 仍有 `torch.cuda.is_available()` 判断（仅影响微调脚本，NPU 上退化为 fp32），不在推理链路内。
