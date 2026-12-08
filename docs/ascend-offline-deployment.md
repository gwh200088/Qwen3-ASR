# Qwen3-ASR 昇腾服务 · 离线部署与内网构建

> 配套：`docs/ascend-deployment-guide.md`（部署/参数/双实例）
> 目标：目标机**零网络**运行；镜像、wheel、模型全部本地提供
> 状态：静态方案；镜像构建与依赖解析需在联网构建机执行，**待真机验证**项见部署手册

---

## 1. 产物清单

| 产物 | 内容 | 体积（约） |
|---|---|---|
| `qwen3-asr-ascend-310p.tar.gz` | 310P 完整镜像（`docker save`） | 7~9GB |
| `qwen3-asr-ascend-910b.tar.gz` | 910B 完整镜像 | 7~9GB |
| `qwen3-asr-models.tar.gz` | 三个模型目录 | 6.3GB |
| `docker-wheels-ascend.tar.gz` | 可选：增量 overlay 用 wheel | 1.5~2GB |

**推荐路径**：在联网构建机直接构建完整 Ascend 镜像 → `docker save | gzip` → 目标机 `docker load`。
`docker/wheels/` 仅用于"目标机已有同版本 Ascend 基座、只更新代码/少量依赖"的增量场景。

---

## 2. 联网构建机准备

### 2.1 拉取官方基座

```bash
docker pull quay.io/ascend/vllm-ascend:v0.23.0.post1        # 910B（A2）
docker pull quay.io/ascend/vllm-ascend:v0.23.0.post1-310p   # 300I Duo（310P）
```

国内加速：仅替换 registry 前缀（`m.daocloud.io/quay.io/...`），保留完整 tag。

### 2.2 构建本项目镜像

```bash
# 310P
docker build -f docker/Dockerfile-qwen3-asr-ascend \
  --build-arg BASE_IMAGE=quay.io/ascend/vllm-ascend:v0.23.0.post1-310p \
  --build-arg TARGET=310p \
  -t qwen3-asr-offline:ascend-310p .

# 910B
docker build -f docker/Dockerfile-qwen3-asr-ascend \
  --build-arg BASE_IMAGE=quay.io/ascend/vllm-ascend:v0.23.0.post1 \
  --build-arg TARGET=910b \
  -t qwen3-asr-offline:ascend-910b .
```

构建期会执行 `pipeline.self_test()`、`device.self_test()`、依赖导入与源码标记检查。
若基座内 torch 为 2.11 而非 2.10，追加 `--build-arg TORCHCODEC_VERSION=0.11.*`。

### 2.3 导出镜像

```bash
docker save qwen3-asr-offline:ascend-310p | gzip > qwen3-asr-ascend-310p.tar.gz
docker save qwen3-asr-offline:ascend-910b | gzip > qwen3-asr-ascend-910b.tar.gz
```

目标机：

```bash
docker load < qwen3-asr-ascend-310p.tar.gz
# 预期末尾：Loaded image: qwen3-asr-offline:ascend-310p
```

---

## 3. 模型打包

三个目录（离线自包含，无需 HF token）：

```text
models/
├── Qwen3-ASR-1.7B/                              # 4.4GB
├── Qwen3-ForcedAligner-0.6B/                    # 1.8GB
└── pyannote-speaker-diarization-community-1/    # 33MB（含 segmentation/ embedding/ plda/）
```

```bash
tar czf qwen3-asr-models.tar.gz -C /data models
# 目标机
mkdir -p /data/models && tar xzf qwen3-asr-models.tar.gz -C /data
ls /data/models/pyannote-speaker-diarization-community-1   # 必须有 segmentation/ embedding/ plda/
```

可选 CAM++ 中文声纹：把 `speech_campplus_sv_zh-cn_16k-common/`（含 `campplus_cn_common.bin` + `config.yaml`）放入 `/data/models/`，启动时加 `--diarizer-embedding campplus --diarizer-embedding-model /models/speech_campplus_sv_zh-cn_16k-common`。

---

## 4. 增量 overlay 构建（可选）

适用：目标机已 load 同版本 Ascend 基座镜像，只更新 `qwen_asr/` 与少量依赖。

### 4.1 在基座镜像内生成 wheelhouse（联网机）

```bash
mkdir -p docker/wheels
docker run --rm -v "$PWD/docker/wheels:/wheels" \
  -v "$PWD/docker/ascend_constraints.py:/tmp/ascend_constraints.py:ro" \
  --entrypoint sh quay.io/ascend/vllm-ascend:v0.23.0.post1-310p -c '
    python3 /tmp/ascend_constraints.py snapshot /tmp/bv.json &&
    pip3 download -d /wheels -c /tmp/bv.json.txt \
      "torchcodec==0.10.*" "silero-vad==6.2.3" \
      "accelerate==1.12.0" "nagisa==0.2.11" "soynlp==0.0.493" "qwen-omni-utils" \
      librosa soundfile sox pytz flask \
      "pyannote.audio==4.0.7"'
```

说明：

- 在**与目标同架构/Python 的基座镜像内**下载，避免平台不匹配；
- **必须带 `-c /tmp/bv.json.txt`（基座护栏约束）**，与构建期解析保持一致：锁死
  torch/torchaudio/torchvision/transformers/tokenizers，避免下载/安装时把 torch 升级
  （实测会把 torch 升到 2.15.0 并拉入 triton 3.9.0，直接破坏 torch_npu 与 vLLM Ascend）；
- **不要用 `--no-deps`**：离线安装需要完整依赖闭包（pyannote 链含 lightning / matplotlib /
  pyannote-core 等）；numpy 会被下载为 `>=2.0,<2.4`（pyannote-core 6.x 要求 `numpy>=2.0`，
  基座 `mistral-common` 要求 `<2.4`、`numba` 要求 `<2.6`；基座自带 1.26.4 不满足），
  该区间由 `ascend_constraints.py` 写入 constraints，离线 wheel 需与之匹配；
- **不要下载/降级 transformers**：vllm-ascend 0.23.0.post1 硬钉 `transformers==5.5.4`（基座自带）；
- `torchcodec` 必须与基座 torch 配对（2.10→0.10.*，2.11→0.11.*）；
- wheel 目录体积约 0.6~1.2GB（含 numpy/scipy/lightning/matplotlib 等）。

Windows 构建机可用 PowerShell：

```powershell
docker run --rm -v "${PWD}/docker/wheels:/wheels" `
  -v "${PWD}/docker/ascend_constraints.py:/tmp/ascend_constraints.py:ro" `
  --entrypoint sh quay.io/ascend/vllm-ascend:v0.23.0.post1-310p -c `
  'python3 /tmp/ascend_constraints.py snapshot /tmp/bv.json; pip3 download -d /wheels -c /tmp/bv.json.txt "torchcodec==0.10.*" "silero-vad==6.2.3" "accelerate==1.12.0" "nagisa==0.2.11" "soynlp==0.0.493" "qwen-omni-utils" librosa soundfile sox pytz flask "pyannote.audio==4.0.7"'
```

### 4.1b aarch64（Kunpeng：300I Duo / 910B 服务器）

基座是多架构镜像，但 `docker save` 只会导出**你本机架构**那一份。给 arm64 主机准备离线包时，
先选出目标硬件的基座（两者是不同镜像）：

```bash
# 310P（Atlas 300I Duo）
BASE=quay.io/ascend/vllm-ascend:v0.23.0.post1-310p
TARGET=310p
TAG=qwen3-asr-offline:ascend-310p

# 910B（A2）
# BASE=quay.io/ascend/vllm-ascend:v0.23.0.post1
# TARGET=910b
# TAG=qwen3-asr-offline:ascend-910b

# 0) 先确认基座 torch 版本（决定 torchcodec：2.10→0.10.*，2.11→0.11.*）
docker run --rm --platform linux/arm64 --entrypoint pip3 "$BASE" show torch

# 1) 联网机上导出 arm64 基座（注意 --platform）
docker pull --platform linux/arm64 "$BASE"
docker save "$BASE" | gzip > "ascend-base-$(basename "$BASE")-arm64.tar.gz"

# 2) wheelhouse：在 arm64 基座内用 pip3 wheel（torch 家族已安装且被 constraints 锁定，会被跳过；
#    不会把 torch 重新下载成 PyPI 版本）。注意 aarch64 不含 torchcodec（见部署手册 §3.1）。
docker run --rm --platform linux/arm64 \
  -v "$PWD/docker/wheels:/w" \
  -v "$PWD/docker/ascend_constraints.py:/tmp/ascend_constraints.py:ro" \
  --entrypoint sh "$BASE" -c '
    python3 /tmp/ascend_constraints.py snapshot /tmp/bv.json &&
    pip3 wheel -c /tmp/bv.json.txt -w /w \
      "silero-vad==6.2.3" "accelerate==1.12.0" "nagisa==0.2.11" "soynlp==0.0.493" \
      "qwen-omni-utils" librosa soundfile sox pytz flask &&
    pip3 wheel --no-deps -c /tmp/bv.json.txt -w /w "pyannote.audio==4.0.7" &&
    pip3 wheel -c /tmp/bv.json.txt -w /w \
      "asteroid-filterbanks>=0.4.0" "einops>=0.8.1" "huggingface-hub>=0.28.1" \
      "lightning>=2.4" "matplotlib>=3.10.0" "opentelemetry-api>=1.34.0" \
      "opentelemetry-exporter-otlp>=1.34.0" "opentelemetry-sdk>=1.34.0" \
      "pyannote-core>=6.0.1" "pyannote-database>=6.1.1" "pyannote-metrics>=4.0.0" \
      "pyannote-pipeline>=4.0.0" "pyannoteai-sdk>=0.3.0" "pytorch-metric-learning>=2.8.1" \
      "rich>=13.9.4" "safetensors>=0.5.2" "torch-audiomentations>=0.12.0" "torchmetrics>=1.6.1"'
```

目标机（arm64）：

```bash
docker load -i ascend-base-*-arm64.tar.gz
docker build -f docker/Dockerfile-qwen3-asr-ascend \
  --build-arg BASE_IMAGE="$BASE" \
  --build-arg TARGET="$TARGET" -t "$TAG" .
docker image inspect "$TAG" --format '{{.Os}}/{{.Architecture}}'   # 应为 linux/arm64
```

如果目标机连 Docker 构建也不允许，可直接在联网 x86 上交叉构建并整镜像交付
（`docker buildx build --platform linux/arm64 ... --load` → `docker save | gzip`，
见部署手册 §3.2），服务器侧只需 `docker load`，无需 wheelhouse 与源码。

> 离线 wheel 目录里出现 `nvidia-*`/`torch-*` 说明约束没生效，检查 `-c /tmp/bv.json.txt` 是否传入。

### 4.2 传包与构建

需要保持目录结构：

```text
/data/patch/
├── docker/
│   ├── Dockerfile-qwen3-asr-ascend
│   └── wheels/            # 4.1 生成的 *.whl
├── qwen_asr/
└── pyproject.toml         # Dockerfile 用 pip install --no-deps /tmp/qwen-asr-src
```

```bash
cd /data/patch
docker build -f docker/Dockerfile-qwen3-asr-ascend \
  --build-arg BASE_IMAGE=qwen3-asr-offline:ascend-310p \
  --build-arg TARGET=310p \
  -t qwen3-asr-offline:ascend-310p .
```

> 第二次构建以"当前 Ascend 镜像"为基座时，依赖已存在、只覆盖代码，速度很快；
> 但请使用新 tag（如 `ascend-310p-2`）保留回退点。

---

## 5. 离线启动

与部署手册 §4 完全一致，额外确保：

- `-e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1`；
- 模型全部用 `/models/...` 本地路径（不要传 HF repo id）；
- 无 pip / apt 网络调用；镜像内依赖已固化。

双实例（300I Duo）：

- 实例 A：`-e ASCEND_VISIBLE_DEVICES=0`、`/dev/davinci0`、端口 `8001:8000`；
- 实例 B：`-e ASCEND_VISIBLE_DEVICES=1`、`/dev/davinci1`、端口 `8002:8000`；
- nginx upstream 指向 8001/8002（见部署手册 §5）。

---

## 6. 离线验证清单

```bash
# 1) 镜像内容
docker run --rm --entrypoint python3 qwen3-asr-offline:ascend-310p -c "
from qwen_asr.service.device import self_test; self_test()
from qwen_asr.service.pipeline import self_test as p; p()
import torchcodec, silero_vad, vllm
print('deps', torchcodec.__version__, vllm.__version__)
"

# 2) 依赖完整性（不联网）
docker run --rm --entrypoint python3 qwen3-asr-offline:ascend-310p -c "
import pyannote.audio, torchcodec, silero_vad, transformers
print('imports ok', pyannote.audio.__version__, transformers.__version__)
"

# 3) 启动日志（见部署手册 §6）
docker logs qwen3-asr 2>&1 | grep -E "设备档位|QwenAsrMiddleware|音频分块"
```

**待真机验证**：NPU 设备可见、算子覆盖、显存/RTF、双实例隔离；静态阶段只能验证导入与纯逻辑。

---

## 7. 已知限制

- 完整镜像约 7~9GB，`docker save/load` 是离线交付主路径；wheel 增量方案仅适合有基座的场景。
- 离线 wheel 目录含 torch/torchaudio 传递依赖（约 1.5~2GB），但安装时不会覆盖基座已满足的同版本包。
- vLLM 0.23 的已知 CVE 在内网离线部署下接受；若需公网暴露，需单独评估升级（会要求 transformers 5.x，超出本分支范围）。
- 本分支已删除 CUDA Dockerfile 与 CUDA 部署文档；CUDA 部署请切回 `main` / `feat/punct-split-diarization-tuning` 分支。
