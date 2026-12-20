# Qwen3-ASR segment + 说话人识别服务 · 完全离线部署方案

> 目标：目标机**零网络**运行，服务全功能可用（vLLM ASR + 强制对齐 + pyannote 说话人识别）。
> 日常部署/升级/参数/运维**优先看 `docs/deployment-guide.md`**；内网增量构建看 `docs/intranet-incremental-build.md`。
> 本文档记录从零准备离线产物（base/app 镜像 + 模型）到目标机部署的完整流程与实测依据。

> **模型来源**：`D:\workplace\TMRI\AI\body_Camera\model\models`（已存在，无需任何下载）。

---

## 0. 本地模型盘点与实测结论

| 模型 | 目录 | 状态 | 离线方案中的角色 |
|---|---|---|---|
| Qwen3-ASR-1.7B | `models/Qwen3-ASR-1.7B`（4.4 GB） | ✅ config 实测可读（`model_type=qwen3_asr`） | ASR 主模型，本地路径直载 |
| Qwen3-ForcedAligner-0.6B | `models/Qwen3-ForcedAligner-0.6B`（1.8 GB） | ✅ config 实测可读 | 对齐模型，本地路径直载 |
| pyannote-speaker-diarization-community-1 | `models/pyannote-speaker-diarization-community-1`（33 MB） | ✅ 管线完整加载实测通过 | 说话人识别管线，本地路径直载 |
| speech_campplus_sv_zh-cn_16k-common（可选） | `models/speech_campplus_sv_zh-cn_16k-common`（27 MB） | 仅 `--diarizer-embedding campplus` 需要 | CAM++ 中文声纹 |
| pyannote-segmentation-3.0 / wespeaker-voxceleb / diarization-3.1 | `models/` 下同名目录 | 不需要 | 仅旧 3.1 管线使用，community-1 不引用 |
| MOSS-Transcribe-Diarize | `models/MOSS-Transcribe-Diarize` | 不需要 | 与本项目无关 |

关键实测（pyannote 4.x 容器内，挂载本地目录）：

```
Pipeline.from_pretrained("<本地目录>/pyannote-speaker-diarization-community-1")
→ PIPELINE OK: SpeakerDiarization（segmentation/embedding 组件真实加载，零网络调用）
```

原因：community-1 的 `config.yaml` 以 `$model/segmentation`、`$model/embedding`、`$model/plda` **相对路径**引用子模型——全部随仓库目录自带，不引用任何外部 HF repo。因此不需要 HF 缓存格式、不需要 HF_TOKEN / 接受门控条款、不需要 hf-mirror；三个模型目录原样打包 → 挂载 → 本地路径启动即可。

---

## 1. 离线产物与原理

### 1.1 产物三件套（联网构建机准备）

| 产物 | 内容 | 体积 |
|---|---|---|
| `qwen3-asr-offline-cu128-base.tar.gz` | 依赖层镜像：Ubuntu 22.04 + Python 3.10 + CUDA 编译器 + 全部 Python 依赖（vllm 0.14 / torch 2.9.1+cu128 / pyannote 4.0.7 / silero-vad 6.2.3 / torchcodec 0.9.x）+ FFmpeg | ~20 GB |
| `qwen3-asr-offline-cu128-app.tar.gz` | 代码层镜像：base + `qwen_asr/` 业务代码（依赖 base，构建秒级、仅数 MB） | ≤ 几十 MB |
| `qwen3-asr-models.tar.gz` | 三个模型目录（ASR 4.4G + aligner 1.8G + community-1 33M；可选 CAM++ 27M） | ~6.3 GB |

> 分层原因见 `deployment-guide.md` §2：改代码只重建/分发 app；依赖变化才重建 base。

### 1.2 离线运行原理

```bash
HF_HUB_OFFLINE=1        # 保险：即使某组件试图访问 HF 也直接走本地/报错，绝不静默联网
TRANSFORMERS_OFFLINE=1  # 同上（transformers 侧）
VLLM_NO_USAGE_STATS=1   # 禁用 vLLM 遥测上报
DO_NOT_TRACK=1          # 禁用其他工具链统计
```

- 三个模型全部传**本地目录路径**（挂载进容器），加载链路不经过 huggingface_hub 的 repo 解析；
- 实测依据：pyannote `Pipeline.from_pretrained` 对目录走 `isdir` 本地分支；transformers/vLLM 对本地路径原生支持；
- `HF_HUB_OFFLINE=1` 作为防触网双保险（pyannote 4.x 加载全部经 `hf_hub_download`，尊重该变量；源码核查无 `HfApi`/`whoami`/`torch.hub` 调用）。

### 1.3 构建机要求

| 项 | 要求 | 原因 |
|---|---|---|
| Docker | **≥ 23.0**（建议，BuildKit 内置） | `Dockerfile-base` 使用 `--mount=type=cache`；`Dockerfile-app` 为纯 COPY/RUN，老版本亦可 |
| 网络 | 构建 base 需访问 Docker Hub / Ubuntu 源 / PyPI（或提供完整离线 wheel 目录） | 构建期 apt + pip 安装（见 §3.2） |
| 磁盘 | ≥ 40 GB 可用 | 镜像 + 构建缓存 + 模型 tar |

构建期网络直连点（`Dockerfile-base`）：

| 直连点 | 何时需要 | 国内不通时的对策 |
|---|---|---|
| `registry-1.docker.io` | 拉取 `nvidia/cuda:12.8.0-base-ubuntu22.04` | mirror 前缀拉取后 retag（§3.2）；或代理 |
| `archive.ubuntu.com` | apt 安装系统包与 CUDA 编译器 | 代理 / 换国内源 |
| `pypi.org` / `files.pythonhosted.org` | pip 安装全部 Python 依赖 | 代理；或提供 `docker/wheels/` 全量 wheel（`intranet-incremental-build.md` §4.2） |

> 不再需要 `github.com`（不编译 flash-attn，不下载 CMake）；不再需要 `hf.co`（模型全部来自本地目录）。

### 1.4 目标机要求（OS 层，与镜像无关）

- NVIDIA 驱动（`nvidia-smi` 可用，建议 ≥ 535）；
- Docker ≥ 20.10（仅 load/run，不构建）+ `nvidia-container-toolkit`。

---

## 2. 关键坑位与实证状态

| # | 坑 | 措施 | 状态 |
|---|---|---|---|
| 1 | PyPI 的 `qwen-asr` 不含 segment/说话人功能（未发布） | base 仅装依赖，app 用本地 `qwen_asr/` 源码覆盖 | ✅ 当前方案 |
| 2 | community-1 子模型需联网拉全？ | 不适用：子模型随仓库自带（`$model/` 相对路径），本地目录自包含 | ✅ 已实测（管线完整加载，零网络） |
| 3 | torchcodec 与 torch 2.9.1 版本配对：0.13+ 要求 torch≥2.11，import 即 `undefined symbol: torch_from_blob` | base Dockerfile 固定 `torchcodec==0.9.*`（torch 2.9 官方配对） | ✅ 已修正，base 构建期冒烟 + 镜像内复验 |
| 4 | pyannote 门控模型 401/403 | 本地目录加载不鉴权 | ✅ 已随本地目录方案消除 |
| 5 | 国内直连 Docker Hub 超时 | mirror 前缀拉取后 retag（§3.2） | ⚠️ mirror 可用性波动，建议多备选 + 代理兜底 |
| 6 | HF_TOKEN 打进镜像层有泄露风险 | 模型外挂目录，全程无 token | ✅ 已消除 |
| 7 | silero-vad 需联网下权重？ | 权重随 wheel 自带，运行时不联网 | ✅ 已实测 |
| 8 | CUDA `-devel` 基座过大（~41GB） | 改用 `nvidia/cuda:12.8.0-base` + 按需补 nvcc/头文件（~0.5GB），镜像瘦至 ~20GB；保留 flashinfer JIT 能力 | ✅ 已实测 |

### 已实证的依赖链（CUDA 12.8 / Python 3.10 容器内验证）

```
vllm 0.14.0 + pyannote.audio 4.0.7 + transformers 4.57.6 + torch 2.9.1+cu128
  + torchcodec 0.9.x（torch 2.9 官方配对）+ silero-vad 6.2.3（分块停顿边界，仅依赖 torch）
→ pip 解析安装成功，全功能模块 import 通过（serve / middleware / diarizer / extensions / scheduler）
→ torchcodec / silero-vad 可实际加载（base 构建期冒烟 + 容器内实测）
```

---

## 3. 阶段一：联网构建机

### 3.1 分支确认

```bash
# 确认在包含全部功能的开发分支（如 feat/vad-chunk-smart-period / dev）
git status --short
```

### 3.2 构建 base 与 app 镜像

```bash
# 国内网络：先从 mirror 拉基座并 retag（直连 docker.io 偶发超时）
docker pull docker.m.daocloud.io/nvidia/cuda:12.8.0-base-ubuntu22.04
docker tag  docker.m.daocloud.io/nvidia/cuda:12.8.0-base-ubuntu22.04 \
            nvidia/cuda:12.8.0-base-ubuntu22.04
# mirror 卡死可换：docker.1ms.run / dockerproxy.net 等

# 1) 依赖层（apt + pip，约 10~30 分钟）
docker build -f docker/Dockerfile-base -t qwen3-asr-offline:cu128-base .

# 2) 代码层（秒级）
docker build -f docker/Dockerfile-app -t qwen3-asr-offline:cu128-app .

# 有代理的环境可追加：--build-arg HTTP_PROXY=... --build-arg HTTPS_PROXY=...
```

说明：
- `.dockerignore` 已排除 `.git`、本地模型目录、`*.tar.gz` 等，base 构建上下文精简；
- base 的 Python 依赖直接解析 `pyproject.toml`（`.[vllm,diarization,vad]`）+ `torchcodec==0.9.*`，业务代码在 app 层覆盖；
- 若 pip 安装因网络抖动失败：Dockerfile 已设 `PIP_RETRIES=10` / `PIP_TIMEOUT=60` 与 apt `Acquire::Retries=5`；直接重试构建即可（BuildKit 缓存已通过的层）。

### 3.3 构建后立即冒烟

```bash
# base 依赖（Dockerfile-base 构建期已内置同款冒烟）
docker run --rm --entrypoint python3 qwen3-asr-offline:cu128-base -c "
import torch, torchcodec, silero_vad, vllm, transformers
silero_vad.load_silero_vad()
print('base OK:', torch.__version__, torchcodec.__version__, vllm.__version__)
"

# app 代码（构建期已跑 compileall + self_test + grep；此处补 import 链路）
docker run --rm --entrypoint python3 qwen3-asr-offline:cu128-app -c "
import warnings; warnings.filterwarnings('ignore')
import vllm, pyannote.audio, transformers, torchcodec, torch
import silero_vad
from qwen_asr.service.middleware import TranscriptionsMiddleware
silero_vad.load_silero_vad()
print('smoke OK:', pyannote.audio.__version__, torchcodec.__version__)
"
```

预期输出 `base OK: 2.9.1+cu128 0.9.x 0.14.0` 与 `smoke OK: 4.0.7 0.9.x`。
**torchcodec 必须能 import 成功**：版本不匹配时在此硬失败。**silero-vad 必须能加载**：分块停顿边界依赖它（不可用时回退能量法，但说明依赖不完整）。

### 3.4 打包模型（本地目录原样打包，无任何下载）

```bash
# Windows 构建机（PowerShell，模型在 D:\workplace\TMRI\AI\body_Camera\model\models）
tar -czf qwen3-asr-models.tar.gz `
  -C "D:\workplace\TMRI\AI\body_Camera\model\models" `
  Qwen3-ASR-1.7B Qwen3-ForcedAligner-0.6B pyannote-speaker-diarization-community-1

# Linux 构建机等价：
# tar czf qwen3-asr-models.tar.gz -C /path/to/models \
#   Qwen3-ASR-1.7B Qwen3-ForcedAligner-0.6B pyannote-speaker-diarization-community-1
```

只打包三个目录（~6.3 GB）；`pyannote-segmentation-3.0` / `wespeaker-*` / `diarization-3.1` / `MOSS-*` 均不需要（community-1 不引用，实测证明）。

打包前完整性检查：

```bash
# community-1 必须含子模型目录（segmentation/embedding/plda 任一缺失即加载失败）
ls "D:\workplace\TMRI\AI\body_Camera\model\models\pyannote-speaker-diarization-community-1"
# 预期：config.yaml + segmentation/ + embedding/ + plda/
```

### 3.5 断网预演（强制闸门：此步不过，禁止打包交付）

用 `--network none` 完全隔离网络，模拟目标机真实离线条件完整启动一次服务：

```bash
mkdir -p rehearsal-models && tar xzf qwen3-asr-models.tar.gz -C rehearsal-models

docker run -d --name offline-rehearsal --network none \
  --gpus all --shm-size 8g \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 \
  -v "$PWD/rehearsal-models:/models:ro" \
  qwen3-asr-offline:cu128-app \
  qwen-asr-serve /models/Qwen3-ASR-1.7B --served-model-name qwen3-asr \
    --host 0.0.0.0 --port 80 \
    --forced-aligner /models/Qwen3-ForcedAligner-0.6B \
    --diarizer /models/pyannote-speaker-diarization-community-1 \
    --max-num-batched-tokens 8192

sleep 180   # 首次加载三模型约 1~3 分钟，按机器调整

# 验证 1：日志无网络错误 / 模型加载成功
docker logs offline-rehearsal 2>&1 | grep -iE "error|401|403|connectionerror|offline" || echo "日志干净"
docker logs offline-rehearsal 2>&1 | grep -iE "aligner|diarizer" | tail -5

# 验证 2：健康检查
docker exec offline-rehearsal wget -qO- http://localhost:80/health/detail

# 验证 3（可选但推荐）：断网下发一条真实转写请求
docker cp test.wav offline-rehearsal:/tmp/test.wav
docker exec offline-rehearsal python3 /data/shared/Qwen3-ASR/examples/example_segment_api.py \
  --file /tmp/test.wav --base-url http://localhost:80

docker rm -f offline-rehearsal
```

任一验证失败 → 按 §7 排查修复后重跑，**禁止带病交付**。

### 3.6 打包镜像

```bash
# 两台产物都要（目标机先 load base，再 load app）
docker save qwen3-asr-offline:cu128-base | gzip > qwen3-asr-offline-cu128-base.tar.gz
docker save qwen3-asr-offline:cu128-app  | gzip > qwen3-asr-offline-cu128-app.tar.gz
```

最终交付物：base tar（~20 GB）+ app tar（数十 MB）+ `qwen3-asr-models.tar.gz`（~6.3 GB）。

---

## 4. 阶段二：传输

```bash
scp qwen3-asr-offline-cu128-base.tar.gz qwen3-asr-offline-cu128-app.tar.gz \
    qwen3-asr-models.tar.gz user@target:/data/offline/
```

> 后续仅升级代码时只需传新构建的 app tar（或按 `intranet-incremental-build.md` 传源码补丁在内网重建 app），不必重传 base。

---

## 5. 阶段三：离线目标机部署

### 5.1 解包

```bash
mkdir -p /data/models
cd /data/offline

docker load < qwen3-asr-offline-cu128-base.tar.gz
docker load < qwen3-asr-offline-cu128-app.tar.gz
tar xzf qwen3-asr-models.tar.gz -C /data/models
# → /data/models/Qwen3-ASR-1.7B
# → /data/models/Qwen3-ForcedAligner-0.6B
# → /data/models/pyannote-speaker-diarization-community-1
```

### 5.2 启动（A10 24GB 单卡，默认参数）

```bash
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
    --max-num-batched-tokens 8192
```

单卡默认拓扑下服务自动注入 `--gpu-memory-utilization 0.70`（日志可见），支持双并发 1h 音频。**`--max-num-batched-tokens 8192` 必须加**（否则长音频请求卡死，见 `deployment-guide.md` §11 #2）。

### 5.3 其他拓扑

两卡 / 三卡 / 四卡 / 指定 ASR 卡（`--asr-devices`，可把 ASR 放到指定物理卡、对齐/说话人放其它卡）见 `docs/deployment-guide.md` §6.6 与 §6.3。核心规则：

- 容器内 `cuda:N` 与容器可见卡顺序一致；`--asr-devices` 按**容器原始编号**重排进程内 `CUDA_VISIBLE_DEVICES`（ASR 在前），避免 Docker/runtime 对 `--gpus` 的排序与 toolkit 校验冲突；
- 扩展模型与 vLLM 不同卡时无需自动注入 0.70，vLLM 用 0.90；同卡时自动注入 0.70；
- `--api-server-count > 1` 不支持，ASR 扩容用 `--tensor-parallel-size`。

### 5.4 长音频经反向代理时（如前置 nginx，必改）

```nginx
client_max_body_size 500m;   # 1h wav 约 230MB 上传
proxy_read_timeout 900s;     # 长音频端到端耗时（含排队等待）
proxy_send_timeout 900s;
```

---

## 6. 离线验证清单

| # | 验证项 | 命令 / 方法 | 通过标准 |
|---|---|---|---|
| 1 | base 依赖冒烟 | §3.3 base 命令 | `base OK: ... 0.9.x 0.14.0` |
| 2 | 断网预演 | §3.5（交付前） | 三项验证全过 |
| 3 | 镜像内容判别 | `deployment-guide.md` §2.2 / §5.1 | grep 各项 ≥1 |
| 4 | 扩展模型加载 | `docker logs qwen3-asr` | aligner / diarizer 加载成功，无网络错误 |
| 5 | 显存预算注入 | `docker logs qwen3-asr` | 单卡拓扑可见"自动注入 0.70"日志 |
| 6 | 健康检查 | `docker exec qwen3-asr wget -qO- http://localhost:80/health/detail` | 200，devices 空闲显存符合预算 |
| 7 | 端到端转写（容器内执行） | 见下 | 返回 segments + speakerSummary |
| 8 | 离线干净性 | `docker logs qwen3-asr` | 无 `ConnectionError` / `requests` 相关错误 |

验证 7 执行方式（镜像内已含 Python 与仓库源码）：

```bash
docker cp test.wav qwen3-asr:/tmp/test.wav
docker exec qwen3-asr python3 /data/shared/Qwen3-ASR/examples/example_segment_api.py \
  --file /tmp/test.wav --base-url http://localhost:80
```

---

## 7. 更新、回滚与故障排查

| 场景 | 操作 |
|---|---|
| 只更新代码 | 内网重建 app（`intranet-incremental-build.md` §3，秒级）或 `docker load` 新 app tar → 重建容器（模型目录不动） |
| 更新依赖 | 重建 base（联网机或离线 wheel）→ 重建 app → 重建容器 |
| 只更新模型 | 替换 `/data/models` 下对应目录后 `docker restart qwen3-asr` |
| 回滚 | 保留上一版 app tag（`docker tag ... cu128-app-bak`）或旧 tar，重建容器 |

常见问题见 `deployment-guide.md` §11；构建/内网问题见 `intranet-incremental-build.md` §6。速查：

| 症状 | 原因 | 解法 |
|---|---|---|
| 构建机拉基础镜像超时 | 国内直连 docker.io 偶发超时 | mirror 前缀拉取 + retag 或代理；重试 |
| `import torchcodec` 报 `Could not load libtorchcodec` / `undefined symbol: torch_from_blob` | torchcodec 与 torch 版本不匹配 | base 已固定 `torchcodec==0.9.*`，重建 base |
| 启动日志 `未安装 silero-vad` | 镜像缺依赖（旧镜像） | 换当前 `cu128-app` 镜像 |
| 服务加载模型报错 / 找不到子模型 | models tar 缺 community-1 的 `segmentation/` / `embedding/` / `plda/` 子目录 | 重新打包三目录齐全 |
| 目标机 `docker exec` 转写示例失败 | test.wav 未拷入容器 / base-url 端口不对 | 先 `docker cp`，容器内端口 80（宿主机才映射 8000） |

---

## 8. 已知限制

- **构建可重复性**：pip 未使用 lock/constraints（`pyproject.toml` 固定主要版本，`torchcodec==0.9.*` 为通配）——不同时间构建的 base 可能存在小版本漂移。缓解：首次成功构建后 `docker run --rm --entrypoint pip3 <base> freeze > build-manifest.txt` 随产物归档，供后续比对复现。
- **vLLM 私有 API 耦合**：engine_client 注入钩子依赖 vLLM 0.14.0 的 `init_app_state` 私有结构；升级 vLLM 必须重新验证该钩子（多 API server 已显式拒绝）。
- **镜像体积**：base ~20GB 主要为 torch/vllm/CUDA 依赖，属必需；app 层仅数 MB。
- **模型版本**：本地模型快照版本未与 HF 最新对齐检查；功能实测以 §3.5 断网预演为准。
