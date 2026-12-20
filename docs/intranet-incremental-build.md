# 内网增量构建操作手册（base + app 两层镜像）

> 适用：`qwen3-asr-offline:cu128-base`（依赖层）+ `qwen3-asr-offline:cu128-app`（代码层）。
> 模型目录见 `docs/deployment-guide.md` §4/§5.2，启动参数见 §6，日常运维见 §9。

## 1. 镜像分层与职责

| 镜像 | 构建文件 | 内容 | 何时重建 |
|---|---|---|---|
| `qwen3-asr-offline:cu128-base` | `docker/Dockerfile-base` | 系统包（python3.10、pip、build-essential、ffmpeg、libsndfile1）+ CUDA 编译器（`cuda-compiler-12-8`、`cuda-cudart-dev-12-8`）+ 全部 Python 依赖（`pyproject.toml` 的 `[vllm,diarization,vad]` + `torchcodec==0.9.*`）；**无业务代码** | 依赖变化时（改 `pyproject.toml` / torchcodec pin / 系统包） |
| `qwen3-asr-offline:cu128-app` | `docker/Dockerfile-app` | base + 全量复制 `qwen_asr/` + 构建期校验（秒级、无网络） | 每次代码发版 |

> 旧的多层镜像（`cu128-align-fallback` / `cu128-diarize-tune` / `cu128-vad-punct` 等）及对应 Dockerfile 已废弃，所有能力已并入当前源码。

- **日常改代码**：只在内网重建 app（构建上下文仅 `Dockerfile-app` + `qwen_asr/`，~0.2MB，秒级完成，无网络）。
- **依赖变化**：在外网/联网构建机重建 base（需要 apt + PyPI，或准备离线 wheel 目录），再把 base 镜像 tar 传入内网（或内网用完整 wheel 目录重建 base），最后重建 app。

## 2. 前置检查（内网目标机）

```bash
# 1) base 镜像必须已存在（app 的 FROM 依赖）
docker images | grep qwen3-asr-offline
# 预期：qwen3-asr-offline   cu128-base   ...   （app 首次部署可不存在，由本流程构建）

# 2) 磁盘：app 构建只增加几 MB 层；base 重建需 ~25GB 余量
df -h /var/lib/docker

# 3) CAM++ 中文声纹模型（仅 --diarizer-embedding campplus 时需要）
ls /data/models/speech_campplus_sv_zh-cn_16k-common
# 预期：campplus_cn_common.bin  config.yaml
```

## 3. 改代码：内网增量构建 app（最常用）

### 3.1 步骤一：在联网机生成补丁包（仓库根目录）

**Windows（PowerShell）：**

```powershell
Remove-Item -Recurse -Force dist\app-patch -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Path dist\app-patch\docker -Force | Out-Null
Copy-Item docker\Dockerfile-app dist\app-patch\docker\
Copy-Item qwen_asr dist\app-patch\qwen_asr -Recurse

# 清理字节码缓存（用 -Filter 而不是 -Include：PowerShell 5.1 下 -Include 会静默失效）
Get-ChildItem dist\app-patch -Recurse -Directory -Filter __pycache__ |
  Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
Get-ChildItem dist\app-patch -Recurse -File -Filter *.pyc |
  Remove-Item -Force -ErrorAction SilentlyContinue

# 【关键】Dockerfile 转 LF（Windows 上编辑过可能是 CRLF，导致 /bin/sh 报 \r: not found）
$p = "dist\app-patch\docker\Dockerfile-app"
[System.IO.File]::WriteAllText($p,
  ([System.IO.File]::ReadAllText($p) -replace "`r`n", "`n"),
  [System.Text.UTF8Encoding]::new($false))

tar -czf dist\qwen3-asr-app-patch.tar.gz -C dist\app-patch docker qwen_asr
```

**Linux / macOS：**

```bash
rm -rf dist/app-patch && mkdir -p dist/app-patch/docker
cp docker/Dockerfile-app dist/app-patch/docker/
cp -r qwen_asr dist/app-patch/
find dist/app-patch -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null
find dist/app-patch -name '*.pyc' -delete 2>/dev/null
sed -i 's/\r$//' dist/app-patch/docker/Dockerfile-app
tar czf dist/qwen3-asr-app-patch.tar.gz -C dist/app-patch docker qwen_asr
```

产物结构（目录层级必须保持：构建上下文根目录下同时有 `docker/` 与 `qwen_asr/`）：

```
app-patch/
├── docker/Dockerfile-app
└── qwen_asr/
```

### 3.2 步骤二：传到内网

```bash
scp dist/qwen3-asr-app-patch.tar.gz user@<target>:/data/
```

### 3.3 步骤三：内网构建（秒级，无网络）

```bash
mkdir -p /data/patch && tar xzf /data/qwen3-asr-app-patch.tar.gz -C /data/patch
cd /data/patch
docker build -f docker/Dockerfile-app -t qwen3-asr-offline:cu128-app .
```

构建期自动校验（任一不过即构建失败）：

1. `compileall` 全量语法编译（防截断/损坏文件进镜像）；
2. `pipeline self_test`（切分/兜底/语气词强切延后等断言组，纯标准库）；
3. `gpu_order self_test`（`--asr-devices` 设备重排，纯标准库）；
4. 能力 grep：`asr-devices`、`period-split-rule`、`audio-chunk-boundary`、`_vad_boundary`、`join_chunk_texts`、`_TAIL_PARTICLES`。

> 若目标机没有 `cu128-base`：先在联网机构建 base 并 `docker save | gzip` 传入 `docker load`（见 §5）。

### 3.4 步骤四：重建容器并验证

```bash
docker rm -f qwen3-asr
docker run -d --name qwen3-asr --restart unless-stopped \
  --gpus '"device=0"' --shm-size 8g -p 8000:80 \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 \
  -v /data/models:/models:ro \
  qwen3-asr-offline:cu128-app \
  qwen-asr-serve /models/Qwen3-ASR-1.7B --served-model-name qwen3-asr \
    --host 0.0.0.0 --port 80 \
    --forced-aligner /models/Qwen3-ForcedAligner-0.6B \
    --diarizer /models/pyannote-speaker-diarization-community-1 \
    --gpu-memory-utilization 0.70 \
    --max-num-batched-tokens 8192
```

验证：

```bash
# 1) 镜像内为新代码（四项均 ≥1）
docker run --rm --entrypoint sh qwen3-asr-offline:cu128-app -c \
  "PKG=/usr/local/lib/python3.10/dist-packages/qwen_asr; \
   grep -c 'asr-devices' $PKG/cli/serve.py; \
   grep -c '_TAIL_PARTICLES' $PKG/service/pipeline.py; \
   grep -c '_vad_boundary' $PKG/inference/utils.py; \
   grep -c 'period-split-rule' $PKG/cli/serve.py"

# 2) 启动日志正常（无 torchcodec / silero / middleware 报错）
docker logs qwen3-asr 2>&1 | grep -iE "error|401|403|connectionerror" || echo "日志干净"
docker logs qwen3-asr 2>&1 | grep -E "音频分块边界检测|Using .* attention backend"

# 3) 端到端转写（可选）
docker cp test.wav qwen3-asr:/tmp/test.wav
docker exec qwen3-asr python3 /data/shared/Qwen3-ASR/examples/example_segment_api.py \
  --file /tmp/test.wav --base-url http://localhost:80
```

### 3.5 回滚（app）

```bash
# 保留上一版 app 镜像：构建前先打备份 tag
# docker tag qwen3-asr-offline:cu128-app qwen3-asr-offline:cu128-app-bak
docker rm -f qwen3-asr
# --gpus/卷/环境变量同 §3.4，镜像改为 qwen3-asr-offline:cu128-app-bak 后重新 docker run
```

## 4. 改依赖：重建 base

### 4.1 联网构建机构建（推荐）

```bash
# 需要：能访问 Docker Hub（拉 nvidia/cuda:12.8.0-base-ubuntu22.04）、Ubuntu 源（apt）、PyPI
# 国内网络可先 mirror 拉基座再 retag：docker pull docker.m.daocloud.io/nvidia/cuda:12.8.0-base-ubuntu22.04
#   && docker tag ... nvidia/cuda:12.8.0-base-ubuntu22.04
docker build -f docker/Dockerfile-base -t qwen3-asr-offline:cu128-base .
docker build -f docker/Dockerfile-app  -t qwen3-asr-offline:cu128-app .
```

要点：

- base 的 Python 依赖**直接解析 `pyproject.toml`**（`pip install ".[vllm,diarization,vad]"`，在临时目录以空包壳安装，不含业务代码），改依赖只需改 `pyproject.toml`；`torchcodec==0.9.*` 由 `docker/Dockerfile-base` 单独固定。
- 构建期冒烟：`import torch, torchcodec, silero_vad, vllm, transformers` + `silero_vad.load_silero_vad()` 失败即构建失败。
- 若 pip 安装偶发网络错误：Dockerfile 已设 `PIP_RETRIES=10`、`PIP_TIMEOUT=60` 与 apt `Acquire::Retries=5`；仍失败可重试构建（pip 缓存挂载保留已下载 wheel）。

### 4.2 内网离线构建 base（有完整 wheel 目录时）

`docker/wheels/` 存在 `*.whl` 时，`Dockerfile-base` 自动改用 `--no-index --find-links=/tmp/wheels` 离线安装（需含**全部**依赖 wheel，包括 pip/setuptools/wheel 与 torch/vllm 等大包）。准备方式（联网机、仓库根目录，在 Linux 容器内下载 cp310 平台 wheel）：

```bash
# 在 nvidia/cuda:12.8.0-base-ubuntu22.04 容器内下载（保证 Python 3.10 / Linux 平台正确）
mkdir -p docker/wheels
docker run --rm -v "$PWD:/w" -w /w nvidia/cuda:12.8.0-base-ubuntu22.04 sh -c '
  apt-get update -qq && apt-get install -y -qq python3 python3-pip >/dev/null 2>&1 &&
  rm -rf /tmp/deps && mkdir -p /tmp/deps/qwen_asr && touch /tmp/deps/qwen_asr/__init__.py &&
  cp pyproject.toml README.md /tmp/deps/ &&
  pip3 download --dest docker/wheels pip setuptools wheel "torchcodec==0.9.*" "/tmp/deps[vllm,diarization,vad]"'
rm -f docker/wheels/qwen_asr-*.whl   # 空包壳 wheel 无需保留
```

> 实际最省事的是**在联网机构建 base 后 `docker save` 传内网**（§5），wheel 目录只适用于内网有完整 wheelhouse 且有构建需求的场景。

### 4.3 base 构建依赖联网点

| 直连点 | 何时需要 | 不通时的对策 |
|---|---|---|
| `registry-1.docker.io` | 拉 `nvidia/cuda:12.8.0-base-ubuntu22.04` | mirror 前缀拉取后 `docker tag` 改名；或代理 |
| `archive.ubuntu.com` | apt 安装系统包与 CUDA 编译器 | 代理 / 换国内源（自行改 sources） |
| `pypi.org` / `files.pythonhosted.org` | pip 安装全部 Python 依赖 | 代理；或提供 `docker/wheels/` 全量 wheel 离线安装 |

## 5. 依赖层 tar 分发（内网无 wheelhouse 时）

```bash
# 联网构建机
docker save qwen3-asr-offline:cu128-base | gzip > qwen3-asr-offline-cu128-base.tar.gz   # 约 20GB
docker save qwen3-asr-offline:cu128-app  | gzip > qwen3-asr-offline-cu128-app.tar.gz     # 仅数 MB（基于 base）
# 内网目标机（先 base 后 app）
docker load < qwen3-asr-offline-cu128-base.tar.gz
docker load < qwen3-asr-offline-cu128-app.tar.gz
```

> app 镜像 tar 依赖 base 镜像已加载；仅升级代码时只需按 §3 增量构建，不必重传 base。

## 6. 故障排查

| 症状 | 原因 | 解法 |
|---|---|---|
| app 构建报 `pull access denied for qwen3-asr-offline:cu128-base` | 目标机没有 base 镜像 | 先按 §5 导入 base，或 `--build-arg BASE_IMAGE=<已有镜像>` |
| 构建校验报 `\r: not found` | Dockerfile 被 Windows 存成 CRLF | 打包前按 §3.1 转 LF |
| 构建校验报 `pipeline self_test` / `gpu_order self_test` 失败 | 源码不完整/截断或混入旧文件 | 清理 `__pycache__`/`*.pyc` 重新打包 |
| 构建失败 `pip` 网络错误 | PyPI 抖动 / 无网络 | 检查 `PIP_RETRIES`；离线构建见 §4.2；或改为传 base tar |
| 内网 base 构建报拉取 `nvidia/cuda` 鉴权超时 | Docker Hub 偶发不可达 | 重试；mirror 拉取后 retag；或改在联网机构建后 `docker save` |
| 启动日志 `未安装 silero-vad` | 镜像缺 silero-vad（用的是旧镜像/base 依赖不全） | 换当前 `cu128-app` 镜像；服务仍可回退能量法 |
| 启动日志 `ConnectionError` / `401` | 有组件试图联网 | 确认 `-e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1` 已传 |
| `import torchcodec` 报 `undefined symbol: torch_from_blob` | torchcodec 与 torch 2.9.1 不匹配 | base 已固定 `0.9.*`；旧镜像换新 base 重 build |

## 7. 速查：构建 / 校验 / 分发

```bash
# 只改代码（内网，秒级）
docker build -f docker/Dockerfile-app -t qwen3-asr-offline:cu128-app .
# 依赖变化（联网）
docker build -f docker/Dockerfile-base -t qwen3-asr-offline:cu128-base .
docker build -f docker/Dockerfile-app  -t qwen3-asr-offline:cu128-app .
# 校验
docker run --rm --entrypoint sh qwen3-asr-offline:cu128-app -c \
  "PKG=/usr/local/lib/python3.10/dist-packages/qwen_asr; grep -c 'asr-devices' $PKG/cli/serve.py; grep -c '_TAIL_PARTICLES' $PKG/service/pipeline.py"
```
