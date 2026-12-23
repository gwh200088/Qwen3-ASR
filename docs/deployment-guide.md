# Qwen3-ASR segment 时间戳 + 说话人识别服务 · 部署操作手册

> 服务镜像（app）：`qwen3-asr-offline:cu128-app` —— 只含 `qwen_asr/` 业务代码，基于下方 base 镜像构建（见 §2）
> 基础镜像（base）：`qwen3-asr-offline:cu128-base` —— 系统包 + 全部 Python 依赖 + CUDA 编译器，不含业务代码
> 构建文件：`docker/Dockerfile-base`（依赖层，依赖变化才重建）/ `docker/Dockerfile-app`（代码层，日常改代码只重建它）
> 历史分层镜像（`cu128` / `cu128-hotfix` / `cu128-punct` / `cu128-punct2` / `cu128-align-fallback` / `cu128-diarize-tune` / `cu128-vad-punct`）及对应 Dockerfile 已废弃，能力全部并入当前源码
> **说话人识别调优**（CAM++ / 人数约束 / 聚类阈值）另见 `docs/diarization-tuning-guide.md`。
> 部署模式：**完全离线**（模型本地目录挂载，全程零网络）
> 服务能力：vLLM ASR 转写 + segment 级时间戳（强制对齐）+ pyannote 说话人识别，支持最长 1 小时音频

---

## 1. 服务能力概览

| 能力 | 说明 |
|---|---|
| ASR 转写 | Qwen3-ASR-1.7B，30 种语言（中/英/粤/日/韩/法/德 等），vLLM 推理 |
| segment 时间戳 | Qwen3-ForcedAligner-0.6B 强制对齐，输出句级 start/end |
| 说话人识别 | pyannote community-1 管线（VBx 聚类 + PLDA；可选切换 CAM++ 中文声纹 + AHC 聚类，见 §2.4），输出 speaker 标签 |
| 最大音频时长 | 3600 秒（1 小时），由 `--max-audio-seconds` 控制 |
| 并发 | 显存感知调度：显存足够则并发（默认双并发），不足自动排队 |
| 接口 | OpenAI 兼容 `POST /v1/audio/transcriptions`（multipart） |
| 部署形态 | Docker 单容器，三模型同卡或分卡拓扑 |

---

## 2. 镜像说明（base + app 两层，重要）

镜像拆为两层，仓库只保留两个构建文件：

| 镜像 tag | 构建文件 | 内容 | 何时重建 |
|---|---|---|---|
| `qwen3-asr-offline:cu128-base` | `docker/Dockerfile-base` | Ubuntu 22.04 + Python 3.10 + `nvidia/cuda:12.8.0-base` 的 cudart/nvcc/头文件 + FFmpeg；**全部 Python 依赖**（由 `pyproject.toml` 的 `[vllm,diarization,vad]` 解析：`vllm==0.14.0` / `torch 2.9.1+cu128` / `pyannote.audio==4.0.7` / `silero-vad==6.2.3`，另固定 `torchcodec==0.9.*`）；**不含 `qwen_asr` 业务代码** | 依赖变化时（改 `pyproject.toml` / torchcodec pin / 系统包） |
| `qwen3-asr-offline:cu128-app` | `docker/Dockerfile-app` | base + 全量覆盖 `qwen_asr/` 源码 + 构建期校验（秒级、纯 COPY、无网络）；`EXPOSE 80` | 每次发版改代码时 |

> 历史分层镜像（`cu128` / `cu128-hotfix` / `cu128-punct` / `cu128-punct2` / `cu128-align-fallback` / `cu128-diarize-tune` / `cu128-vad-punct`）及对应 Dockerfile 已废弃；它们的全部能力都已并入当前 `qwen_asr/` 源码，随 app 镜像发布。旧 tag 仅在运行中的环境里可作回退点，不再有对应构建文件。

### 2.1 分层原则与构建命令

**改代码（日常发版）**——只重建 app，构建上下文只有 `qwen_asr/`（约 0.2MB），不需要网络：

```bash
# 仓库根目录
docker build -f docker/Dockerfile-app -t qwen3-asr-offline:cu128-app .
```

**改依赖**——先重建 base（apt + PyPI 安装，约 10~30 分钟），再重建 app：

```bash
docker build -f docker/Dockerfile-base -t qwen3-asr-offline:cu128-base .
docker build -f docker/Dockerfile-app  -t qwen3-asr-offline:cu128-app .
```

- base 的依赖**单一来源**是 `pyproject.toml`：`Dockerfile-base` 将 `pyproject.toml` + `README.md` + 空包壳 `qwen_asr/__init__.py` 放进 `/tmp/qwen-asr-deps` 后安装 `.[vllm,diarization,vad]`——只装依赖、dist-info 元数据与 console scripts（`qwen-asr-serve` 等），业务代码由 app 镜像复制覆盖。`torchcodec==0.9.*` 不在 extras 中，由 base Dockerfile 单独固定（torch 2.9 的官方配对；0.13+ 要求 torch≥2.11，import 报 `undefined symbol: torch_from_blob`，见 §11 #6）。
- base 基于 `nvidia/cuda:12.8.0-base-ubuntu22.04`（不用 `-devel`，省约 9GB），补装 `cuda-compiler-12-8` + `cuda-cudart-dev-12-8`（约 0.5GB）保留 flashinfer JIT 所需 nvcc/头文件；apt 补 `build-essential`（pip 回退 sdist 时需编译器）。
- base 构建期冒烟：`import torch, torchcodec, silero_vad, vllm, transformers` 且 `silero_vad.load_silero_vad()`。app 构建期校验：`compileall` + `pipeline.self_test()` + `gpu_order.self_test()` + 关键参数/代码 grep（缺任一即构建失败）。
- 模型（Qwen3-ASR-1.7B / Qwen3-ForcedAligner-0.6B / pyannote community-1 / CAM++）**不打进镜像**，运行时只读挂载（§5.2）；`HF_HUB_OFFLINE=1` 保证离线。
- 内网离线构建（免重传 base 镜像、只传源码补丁在目标机构建 app）见 `docs/intranet-incremental-build.md`。

### 2.2 镜像内容判别

```bash
# app 镜像（当前版本）：四项应分别输出 ≥1（--asr-devices / 语气词强切延后 / VAD 分块 / 句点规则）
docker run --rm --entrypoint sh qwen3-asr-offline:cu128-app -c \
  "PKG=/usr/local/lib/python3.10/dist-packages/qwen_asr; \
   grep -c 'asr-devices' $PKG/cli/serve.py; \
   grep -c '_TAIL_PARTICLES' $PKG/service/pipeline.py; \
   grep -c '_vad_boundary' $PKG/inference/utils.py; \
   grep -c 'period-split-rule' $PKG/cli/serve.py"

# base 镜像（依赖版本）：torch / torchcodec / silero-vad / vllm
docker run --rm --entrypoint python3 qwen3-asr-offline:cu128-base -c \
  "import torch, torchcodec, silero_vad, vllm; print(torch.__version__, torchcodec.__version__, vllm.__version__)"
```

### 2.3 应急热补丁（不重打镜像）

```bash
# 把仓库中改动的文件复制进运行中的容器并重启（容器删除后失效，仅用于应急/快速验证）：
docker cp qwen_asr/cli/serve.py qwen3-asr:/usr/local/lib/python3.10/dist-packages/qwen_asr/cli/
docker restart qwen3-asr
```

正式发布请重建 app 镜像；`docker cp` 的修改随容器删除而丢失。

### 2.4 CAM++ 中文声纹与说话人识别能力

默认 `--diarizer-embedding wespeaker`（pyannote community-1 现状：英文域声纹 + VBx/PLDA 聚类）。可切换 `--diarizer-embedding campplus` 加载 **CAM++ 中文声纹**（ModelScope `iic/speech_campplus_sv_zh-cn_16k-common`，192 维，中文语料训练）+ 3.1 式 AHC 余弦聚类，从向量层面缓解中文相近男声被合并；需另配 `--diarizer-embedding-model /models/speech_campplus_sv_zh-cn_16k-common`（目录含 `campplus_cn_common.bin` + `config.yaml`，约 27MB；缺失/注入失败启动即报错，不静默回退）。模型目录放置见 §5.2。

说话人调参（服务级默认，请求级 `min_speakers` / `max_speakers` 未传时回退到此值）：

- `--diarization-min-speakers` / `--diarization-max-speakers`：人数约束，固定人数场景（如已知双人对话）设 `min=max=N` 最直接；
- `--diarization-clustering-threshold`：聚类阈值覆写（合法区间 (0, 2)；调低更倾向拆分，过度调低会过分割；两条聚类路径默认值不同，以部署机模型 `config.yaml` 为准）；
- `--diarization-min-cluster-size`：聚类结束后小簇合并的最小簇大小（仅 `campplus` 模式生效；发言很少的人被整簇吞掉时设 `2`~`4`，`1` = 关闭小簇合并）；
- 参数组合告警：`campplus` + `--diarizer ""` → WARNING 不阻断；`wespeaker` + `--diarizer-embedding-model` → 忽略 + WARNING。

启用 CAM++ 的完整启动命令（基于 §6.1 标准拓扑，可直接复制；调优方法见 `docs/diarization-tuning-guide.md`）：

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
    --diarizer-embedding campplus \
    --diarizer-embedding-model /models/speech_campplus_sv_zh-cn_16k-common \
    --gpu-memory-utilization 0.70 \
    --max-num-batched-tokens 8192
# 固定双人对话可再加：--diarization-min-speakers 2 --diarization-max-speakers 2
# 验证注入成功：docker logs qwen3-asr 2>&1 | grep "CAM++"（见 §7.1）
```

一键回退：`--diarizer-embedding wespeaker`（无需换镜像）。

### 2.5 文本优先切分与对齐兜底

segment 切分改为**文本优先**：切点直接扫描 `full_text` 的句末标点（`。！？；.!?;` + 换行）及粗段字符区间边界，不再依赖对齐 token 序列；单个 token 文本匹配失败只损失它自己的时间锚点（局部回退），不会让整份音频的标点切分失效。三层结构：

1. **文本层** `_split_text_spans`：扫描全文按句末标点划分，粗段字符区间边界强制切分；
2. **时间映射层** `_map_items_to_chars` / `_assign_item_buckets`：对齐 item → 字符区间（局部回退），按字符起点归属文本段；
3. **段内细分**：段长强切、`hybrid` 模式的间隙/说话人变化切分、粗段内按字符偏移在块区间上线性分摊时间戳。

- **拼接无损由构造保证**：段文本是 `full_text[c_start:c_end]` 的划分（相邻区间首尾相接），`"".join(segments[].text) == text` 恒成立；句末标点之后的空白归入前一段（段文本可能以空白结尾）。唯一例外：某文本段的对齐 item 全部匹配失败时退化为 item 文本拼接（§12）。
- **对齐逐块空 items 兜底**：某块对齐返回空 items 或结果未被 item 覆盖时，该块单独产出粗粒度兜底段（时间戳按字符偏移线性近似，最坏整块 180s）；每次兜底打 WARNING `粗粒度兜底` / `未被 item 覆盖`（§7.4 校验 3）。
- **粗段内部同样按标点切分**；粗段内部完全无句末标点时仍产出整块单段（最长 180s，刻意保留，见 §12）。
- **切分维度模式**：
  - `--segment-split-mode punctuation`（**默认**）：只按句末标点 + 段长（+ 跨兜底块边界）切分，静音间隙与句中说话人变化不切（直接修复"一句话被拆成两段"）；无标点两人同段时 `speaker` 为词级主导投票、`speakers` 为去重集合；
  - `hybrid`（上一代行为）：标点 + 间隙（`--segment-gap-threshold`，默认 2.0s）+ word 模式说话人变化三维混合；`--speaker-merge-gap` 及短插话保护仅此模式生效。

### 2.6 段长强切遇极短语气词延后

默认 `punctuation` 模式下，段长 `--max-segment-seconds`（默认 30s）是唯一的非标点切分来源，会恰好切在"…二十个是 | 吧？"这类句尾语气词之前（两段中间无标点）。规则：仅当**只有段长**触发切分、且当前 item 是极短语气词（剥离标点后 ≤2 字且首字为 `吧呢吗啊呀哦嘛啦哇呗咯哟哈嘞呐咦喽`）时，**延后一次**切分把该语气词并入前段，让切点落到它之后；延后后段长上限放宽 `_TAIL_PARTICLE_DEFER_SECONDS = 2.0` 秒（即实际上限 = `--max-segment-seconds` + 2s）。硬边界（粗段/失败块）与间隙触发的切分**不延后**。

常量在 `qwen_asr/service/pipeline.py`（`_TAIL_PARTICLES` / `_TAIL_PARTICLE_DEFER_SECONDS`）；回滚 = 清空 `_TAIL_PARTICLES`。`pipeline.self_test()` 含对应断言组。

### 2.7 句点智能规则 / silero-vad 停顿分块 / 块边界补空格

**1. ASCII 句点智能切分（`--period-split-rule {smart,legacy}`，缺省 `smart`）**

修复"任何 ASCII `.` 都被当作句末标点"导致的误切：`smart` 下句末句点须三条同时满足（`pipeline._is_sentence_period`）：

1. 不是小数——点前一位与点后一位都是 ASCII 数字（`3.14` / `1.2.3`）；
2. 点串（含闭合引号/括号）之后不是 ASCII 字母/数字——排除 `U.S.A` / `www.example.com` / `No.5`（中文之间无空格的 `戊.己` 仍按句末处理）；
3. 点前 ASCII 词不在有限缩写表（`mr mrs ms dr prof sr jr st mt no fig vs etc co ltd inc dept est approx corp e.g i.e a.m p.m ph.d b.a m.a u.s u.k u.n`）。

示例：`金额3.14万元。` / `版本1.2.3 发布。` / `Mr. Smith came. He left.` / `No. 5 is here. OK.` / `U.S.A. Then` / `www.example.com` 不再被误切。`legacy` 恢复"见点就切"；`--punctuation-split off` 时本参数被忽略（启动 WARNING）。缩写表有限，未收录缩写仍会切（§12）。

**2. silero-vad 停顿分块（`--audio-chunk-boundary {vad,energy}`，缺省 `vad`）**

长音频分块（segment 模式 180s / 标准模式 1200s）的切点取目标切点 ±5s 窗口内**距目标最近的语音停顿**（silero-vad 静音间隙）：只对窗口做 VAD（开销与块数成正比）；窗口内无可用停顿、silero-vad 不可用/推理失败 → 自动回退能量法并只告警一次；`energy` 强制旧行为。不变量不变：分块首尾相接、拼接与原音频逐采样一致、短块补零。日志：`音频分块 N 块（单块上限 Xs）：VAD 停顿边界 a 个，能量法回退 b 个`。

**3. 分块文本拼接补空格（`join_chunk_texts`）**

相邻块仅在"前块以 ASCII 字母数字/ASCII 标点/闭合符结尾、后块以 ASCII 字母数字/开引号开头"时补一个空格（修复 `wordnext` / `.The` 粘连）；中文及中英相接不补。兜底块字符区间按同一偏移计算。

**行为变化速查**：含小数/缩写/域名的句子不再被切碎（依赖段数的下游逻辑需复核）；长音频分块位置可能变化（落在停顿处，块级文本随之微变）；英文块边界多一个空格。

---

## 3. 部署前提（目标机要求）

| 项 | 要求 | 检查命令 |
|---|---|---|
| NVIDIA 驱动 | ≥ 535（CUDA 12.8 兼容） | `nvidia-smi` |
| GPU 数量确认 | 启动命令的 `--gpus device=N` 序号必须 < 实际卡数 | `nvidia-smi -L` |
| Docker | ≥ 20.10（仅 load/run，不构建） | `docker version` |
| nvidia-container-toolkit | 已安装并配置 | `docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu22.04 nvidia-smi` |
| 磁盘 | ≥ 40 GB（base+app 约 20GB + 模型 ~6.3GB + 运行余量） | `df -h` |
| 网络 | 无要求（离线运行） | — |

> **GPU 序号注意**：`--gpus '"device=0,1"'` 在单卡机上会直接报 `nvidia-container-cli: device error: 1: unknown device`（容器停留 Created 状态）。务必先 `nvidia-smi -L` 确认卡数再写序号。

---

## 4. 模型清单（必需的三个目录）

| 模型 | 体积 | 角色 | 容器内路径 |
|---|---|---|---|
| `Qwen3-ASR-1.7B` | 4.4 GB | ASR 主模型 | `/models/Qwen3-ASR-1.7B` |
| `Qwen3-ForcedAligner-0.6B` | 1.8 GB | 强制对齐模型 | `/models/Qwen3-ForcedAligner-0.6B` |
| `pyannote-speaker-diarization-community-1` | 33 MB | 说话人识别管线 | `/models/pyannote-speaker-diarization-community-1` |
| `speech_campplus_sv_zh-cn_16k-common`（可选） | 27 MB | CAM++ 中文声纹模型（`--diarizer-embedding campplus` 时必需，见 §2.4） | `/models/speech_campplus_sv_zh-cn_16k-common` |

**不需要的模型**：`pyannote-speaker-diarization-3.1`、`pyannote-segmentation-3.0`、`pyannote-wespeaker-voxceleb-resnet34-LM`、`MOSS-Transcribe-Diarize`。
原因：community-1 管线是**自包含**的——其 `config.yaml` 以相对路径（`$model/segmentation`、`$model/embedding`、`$model/plda`）引用子模型，三个子模型全部随目录自带，不引用任何外部 HF 仓库。

**部署前完整性检查**（community-1 缺任一子目录即加载失败）：

```bash
ls /data/models/pyannote-speaker-diarization-community-1
# 预期输出包含：config.yaml  segmentation/  embedding/  plda/

ls /data/models/Qwen3-ASR-1.7B
# 预期包含：config.json  *.safetensors  preprocessor_config.json  tokenizer_config.json ...

ls /data/models/Qwen3-ForcedAligner-0.6B
# 预期包含：config.json  model.safetensors  ...

# 可选：启用 CAM++ 中文声纹（--diarizer-embedding campplus）时检查
ls /data/models/speech_campplus_sv_zh-cn_16k-common
# 预期包含：campplus_cn_common.bin  config.yaml
```

---

## 5. 安装步骤

### 5.1 导入镜像

```bash
# app 镜像依赖 base 镜像：两台都需先 load base（仅一次），再 load app
docker load < qwen3-asr-offline-cu128-base.tar.gz
# 预期末尾：Loaded image: qwen3-asr-offline:cu128-base
docker load < qwen3-asr-offline-cu128-app.tar.gz
# 预期末尾：Loaded image: qwen3-asr-offline:cu128-app

docker images | grep qwen3-asr-offline   # 确认 base 与 app 都存在
```

**导入后立即判别镜像内容**（确认是本次版本，避免误用旧镜像；命令同 §2.2）：

```bash
docker run --rm --entrypoint sh qwen3-asr-offline:cu128-app -c \
  "PKG=/usr/local/lib/python3.10/dist-packages/qwen_asr; \
   grep -c 'asr-devices' $PKG/cli/serve.py; \
   grep -c '_TAIL_PARTICLES' $PKG/service/pipeline.py; \
   grep -c '_is_sentence_period' $PKG/service/pipeline.py; \
   grep -c '_vad_boundary' $PKG/inference/utils.py"
# 四项均输出 ≥ 1 = 当前版本；任一项报错或输出 0 = 旧镜像
```

> 若判别为旧镜像，或需回退，见 §9 运维表的"更新代码 / 回滚"两行。

### 5.2 解包模型

```bash
mkdir -p /data/models
tar xzf qwen3-asr-models.tar.gz -C /data/models
# 解包后：
# /data/models/Qwen3-ASR-1.7B
# /data/models/Qwen3-ForcedAligner-0.6B
# /data/models/pyannote-speaker-diarization-community-1
```

> 可选：启用 CAM++ 中文声纹（`--diarizer-embedding campplus`，§2.4）时，另将
> `speech_campplus_sv_zh-cn_16k-common/` 目录（构建机 ModelScope 下载产物，~27MB）
> 放入 `/data/models/`——无需重打模型 tar，**也无需改启动命令的 `-v` 挂载参数**（`-v
> /data/models:/models:ro` 已覆盖，新目录自动可见，仅需重建容器追加启动参数）。
> 必需文件仅 `campplus_cn_common.bin` + `config.yaml` 两个（目录根部）；`examples/`
> 子目录（3 条示例音频 ~436KB）仅供离线自测，可不传。若在部署机重新从 ModelScope
> 下载（而非拷贝构建机产物），注意目录结构必须一致——两个必需文件直接位于目录
> 根部，**不要套双层目录**（`.../speech_campplus_sv_zh-cn_16k-common/speech_campplus_sv_zh-cn_16k-common/` 为错误结构，启动时找不到权重即报错）。

### 5.3 冒烟验证（镜像内依赖完整性，可选但推荐）

```bash
docker run --rm --entrypoint python3 qwen3-asr-offline:cu128-app -c "
import warnings; warnings.filterwarnings('ignore')
import vllm, pyannote.audio, transformers, torchcodec, torch
import silero_vad
from qwen_asr.service.middleware import TranscriptionsMiddleware
silero_vad.load_silero_vad()
print('smoke OK:', pyannote.audio.__version__, torchcodec.__version__)
"
# 预期输出：smoke OK: 4.0.7 0.9.x（silero-vad 可加载且不报错；旧镜像无 silero_vad 会在此 ImportError）
```

---

## 6. 启动服务

### 6.1 标准启动（A10 24GB 单卡，实机验证通过）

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
    --gpu-memory-utilization 0.70 \
    --max-num-batched-tokens 8192
```

首次启动加载三个模型约需 **1~3 分钟**，用 `docker logs -f qwen3-asr` 观察，看到 vLLM `Uvicorn running on ...` 即就绪。

> **默认行为说明（§2.7）**：`--period-split-rule smart` / `--audio-chunk-boundary vad` 均为缺省值，
> 无需显式传入；启动日志应出现 `音频分块边界检测：silero-vad（语音停顿）`，若出现 `未安装 silero-vad`
> WARNING 说明镜像依赖不完整（用错旧镜像；服务仍可用但会自动回退能量法，请换 `cu128-app` 镜像）。

> **`--max-num-batched-tokens 8192` 必须加**：vLLM 默认值 2048 会导致长音频请求停滞卡死（详见 §11 #2），该参数是本次实机调试确认的关键修复。

> **启动后请执行 §7.4 的三项切分质量校验**（拼接无损 / 段数与最长段 / 兜底块日志）。

> 上述命令已含本版全部默认行为（punctuation 切分模式 + wespeaker 声纹），无需额外参数。
> **中文双人对话场景推荐**（相近男声被合并时，参数追加在 `qwen-asr-serve` 命令尾部，见 §2.4 与 `docs/diarization-tuning-guide.md`）：
>
> ```bash
>     --diarization-min-speakers 2 --diarization-max-speakers 2 \
>     --diarizer-embedding campplus \
>     --diarizer-embedding-model /models/speech_campplus_sv_zh-cn_16k-common
> ```

### 6.2 Docker 参数说明

| 参数 | 值 | 说明 |
|---|---|---|
| `--name` | `qwen3-asr` | 容器名，后续 docker exec/logs 均用它 |
| `--restart unless-stopped` | — | 异常退出自动重启（手动 stop 不重启） |
| `--gpus '"device=0"'` | 按需 | 显式指定 GPU 序号，**序号必须 < 实际卡数**（否则启动即报 unknown device，见 §11 #1）；多卡机上避免暴露全部 GPU |
| `--shm-size 8g` | — | vLLM 共享内存需求（NCCL / tensor 并行通信） |
| `-p 8000:80` | 按需 | 宿主机 8000 → 容器 80；多实例部署时改宿主端口 |
| `-v /data/models:/models:ro` | 按需 | 模型目录**只读挂载**，容器内统一从 `/models` 读取 |
| `-e HF_HUB_OFFLINE=1` | 必须 | 强制 huggingface_hub 离线（防任何组件静默联网） |
| `-e TRANSFORMERS_OFFLINE=1` | 必须 | transformers 侧离线 |
| `-e VLLM_NO_USAGE_STATS=1` | 必须 | 禁用 vLLM 遥测上报 |
| `-e DO_NOT_TRACK=1` | 必须 | 禁用其他工具链统计 |
| `-e ASR_API_KEY=...` | 可选 | 开启接口鉴权。设置后 `/v1/audio/transcriptions` 必须携带 `Authorization: Bearer <key>`；不设置则保持匿名调用（默认） |

> `--gpus` 引号写法：Linux bash 与 Windows PowerShell 均为 `--gpus '"device=0"'`（外双内单）。

### 6.3 服务启动参数（qwen-asr-serve 扩展参数）

以下参数由 `qwen-asr-serve` 解析剥离，**不会**透传给 vLLM：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--forced-aligner` | `Qwen/Qwen3-ForcedAligner-0.6B` | 对齐模型名/本地路径。**离线部署必传本地路径**；显式传空串（`--forced-aligner ""`）禁用对齐功能 |
| `--diarizer` | `pyannote/speaker-diarization-community-1` | 说话人识别管线名/本地路径。**离线部署必传本地路径**；显式空串禁用 |
| `--pyannote-token` | 无 | HF 访问令牌（联网加载门控模型用）。**离线本地路径加载不需要**，缺省依次取环境变量 `PYANNOTE_API_TOKEN` / `HF_TOKEN` |
| `--diarization-min-speakers` | 无 | 说话人数下限服务级默认（无 = 不约束）：请求级 `min_speakers` 未传时回退到此值，透传 pyannote 聚类约束；**固定人数场景（如已知双人对话）设 min=max=2 效果最直接**（缓解相近说话人被合并） |
| `--diarization-max-speakers` | 无 | 说话人数上限服务级默认（无 = 不约束）：请求级 `max_speakers` 未传时回退到此值；与下限同时设置时下限不得大于上限（启动报错） |
| `--diarization-clustering-threshold` | 无 | 说话人聚类阈值服务级覆写，合法区间 (0, 2)；**调低更倾向拆分说话人**（过度调低会过分割一人成多）；无 = 管线默认（wespeaker/VBx 与 campplus/AHC 两条路径默认值不同，以部署机模型 config.yaml 为准）。仅 diarizer 启用时生效。**注意是距离空间**：余弦相似度 ≈ 1 − 该值 |
| `--diarization-min-cluster-size` | 无（管线默认 12） | 聚类最小簇大小服务级覆写（正整数）。聚类结束后样本数少于该值的簇会被**合并到最近簇**——**发言很少的说话人（只说几句话）会被整个吞掉**。此类场景建议设 `2`~`4`；`1` = 关闭小簇合并（需配合 `--diarization-clustering-threshold` 防过分割）。**仅 `--diarizer-embedding campplus` 生效**，wespeaker 模式传入会 WARNING 并忽略。详见 `docs/diarization-tuning-guide.md` §2.4 |
| `--diarizer-embedding` | `wespeaker` | diarization 声纹向量化模式：`wespeaker`（默认，community-1 管线现状，英文域声纹 + VBx 聚类）/ `campplus`（CAM++ 中文声纹 + 3.1 式 AHC 余弦聚类，缓解中文相近男声被合并，见 §2.4；需配 `--diarizer-embedding-model`） |
| `--diarizer-embedding-model` | 无 | CAM++ 声纹模型本地目录（`campplus` 模式**必填**，含 `campplus_cn_common.bin` + `config.yaml`）；`wespeaker` 模式传入被忽略并告警。目录缺失/注入失败启动即报错（不静默回退） |
| `--aligner-device` | `cuda:0` | 对齐模型设备；分卡部署时如 `cuda:1` / `cuda:2`（传了 `--asr-devices` 时按容器原始编号解释，见 §6.6） |
| `--diarizer-device` | `cuda:0` | 说话人识别设备；分卡部署时如 `cuda:1` / `cuda:2`（同上） |
| `--asr-devices` | 空（不重排） | ASR（vLLM）占用的卡：容器原始可见设备编号，逗号分隔（如 `2` 或 `2,3`；数量须等于 `--tensor-parallel-size`）。启动时把进程内 `CUDA_VISIBLE_DEVICES` 重排为「ASR 卡在前、其余卡按原序」，不依赖 Docker `--gpus` 列表顺序，也不触发 toolkit 对该环境变量的顺序一致性校验（§6.6） |
| `--max-concurrent-tasks` | `2` | segment 任务最大并发数（超过即进等待队列） |
| `--gpu-reserve-mb` | `1024` | 每设备显存安全余量（MB），准入控制用 |
| `--max-audio-seconds` | `3600.0` | 单条音频时长上限（秒），超限返回 400 |
| `--max-audio-bytes` | `524288000` | 音频体积上限（字节，默认 500MB）。**multipart 上传与 `audio_url` 下载共用此上限**；上传超限返回 413，URL 下载超限返回 400 |
| `--segment-gap-threshold` | `2.0` | 相邻词之间**无句末标点**时触发切分的静音间隙阈值（秒，含边界值）；句末标点处恒切分；**仅 hybrid 切分模式生效**（punctuation 模式下为无操作参数，切分规则详见 §8.3.3） |
| `--punctuation-split` | `on` | 句末标点硬切分开关（`on`/`off`）：`on` 时句末标点处恒切分（切分维度模式由 `--segment-split-mode` 选择）；`off` 为纯间隙切分（segment-split-mode 被忽略，段文本标点恢复现状语义）。pre-punct 旧行为回退组合 = `off` + `--segment-gap-threshold 0.8`（见 §8.3.3） |
| `--segment-split-mode` | `punctuation` | segment 切分维度模式（仅 `--punctuation-split on` 时生效）：`punctuation`（默认，只按**句末标点 + 段长兜底**切分，静音间隙与句中说话人变化不切——修复"一句话被拆成两段"）/ `hybrid`（标点 + 间隙 + 说话人变化三维混合，上一代 punct 行为；`--segment-gap-threshold` 与 `--speaker-merge-gap` 仅此模式生效） |
| `--period-split-rule` | `smart` | ASCII 句点规则（`smart`/`legacy`，仅 `--punctuation-split on` 时生效）：`smart`（默认）仅句末句点切分——小数 `3.14`、常见缩写 `Mr.`/`No.`、点后紧跟字母的 `U.S.A.`/域名不切；`legacy` 恢复"任何句点都切"的旧行为。规则细节与缩写表见 §2.7 / §8.3.3 |
| `--audio-chunk-boundary` | `vad` | 长音频分块（segment 模式 180s / 标准模式 1200s）的边界检测：`vad`（默认）silero-vad 在目标切点 ±5s 内找语音停顿，不可用时自动回退能量法并只告警一次；`energy` 强制最低能量点（上一代行为）。分块不变量（拼接逐采样一致）不受影响 |
| `--max-segment-seconds` | `30.0` | segment 最大段长（秒）。强切点恰好落在极短语气词（`吧？`/`呢`…）之前时延后一次切分，实际段长上限为 `本值 + 2s`（§8.3.3） |
| `--align-batch-size` | `4` | 对齐批大小（亦为标准模式 ASR 并发上限） |
| `--speaker-attribution` | `word` | 说话人归属模式：`word`（默认，词中点投票归属；说话人变化切分与同人二次聚合仅 hybrid 切分模式生效，见 §8.3.3）/ `segment`（段级重叠投票，升级前行为）。两种模式下逐块对齐容错与粗段兜底均生效 |
| `--speaker-merge-gap` | `2.0` | word 模式同人相邻段合并阈值（秒）：自然停顿 < 该值且间隙无他人插话时合并为一段；`0` 表示不合并；负值启动报错；仅 word 归属模式且 **hybrid 切分模式**下生效（punctuation 模式下无操作——切分不含间隙维度，相邻段已由标点/段长边界确定）。**默认参数（gap 2.0 / merge_gap 2.0）下聚合不再触发**——间隙切分需间隙 ≥ 2.0s 与合并条件间隙 < 2.0s 互斥（无标点同人停顿 < 2.0s 本就不切分，无需聚合愈合）；仅当显式配置该值**大于** `--segment-gap-threshold` 时聚合生效（如旧组合 gap 0.8 + merge_gap 2.0） |

**位置参数**：`qwen-asr-serve <model_path>` 为 ASR 主模型路径（必须是 argv 中首个非 flag 参数，或用 `--model` 显式指定）。

### 6.4 透传给 vLLM 的常用参数

未在上表中的参数原样转发 vLLM CLI，常用项：

| 参数 | 示例 | 说明 |
|---|---|---|
| `--served-model-name` | `qwen3-asr` | API 请求中 `model` 字段须匹配此名 |
| `--host` / `--port` | `0.0.0.0` / `80` | 监听地址（容器内统一 80，经 `-p` 映射） |
| `--gpu-memory-utilization` | `0.70` | vLLM 显存预分配比例。**单卡默认拓扑且未显式指定时，服务自动注入 0.70**（日志可见 WARNING 提示）；扩展模型在独立 GPU 时可用满默认 0.90 |
| `--max-num-batched-tokens` | `8192` | **必须 ≥ 8192**（详见下方专述） |
| `--max-model-len` | — | 序列长度上限（一般无需调整） |
| `--api-server-count` | 默认 1 | **扩展功能不支持 > 1**，启动即报错拒绝（多进程会导致扩展钩子静默失效） |

**`--max-num-batched-tokens` 专述（实机踩坑，务必阅读）**：

- 服务端把长音频切成 **180 秒/块** 送 ASR，单块 prompt 约 **4500 token**；
- vLLM 启用 chunked prefill 时默认 `max_num_batched_tokens=2048`，4500 > 2048 → 单块 prompt 被迫走"多模态拆分 prefill"路径；
- vLLM 0.14.0 该路径存在停滞缺陷：日志表现为 `Running: N reqs` + `0.0 tokens/s` 持续不动，GPU 利用率 0%，请求永不完成（短音频不受影响，因为一次 prefill 即完成）；
- **解法：启动时显式传 `--max-num-batched-tokens 8192`**，让单块一次 prefill 完成，彻底绕开拆分路径；
- 显存代价：无（KV cache 大小由 vLLM 按剩余显存自算，该参数只影响单步 prefill 的 token 预算）；A10 24GB 实测无压力；
- 生效确认：启动日志应出现 `Chunked prefill is enabled with max_num_batched_tokens=8192`。

### 6.5 显存布局参考（A10 24GB 单卡实测，gmu=0.70）

| 进程 | 显存占用 | 说明 |
|---|---|---|
| vLLM EngineCore | ~16.7 GB | 主模型权重 + KV cache 池 |
| 主进程（aligner + diarizer 常驻） | ~2.4 GB | 对齐/说话人模型权重 |
| **启动后空闲** | **~3.9 GB** | 调度器准入的判据 |

单任务准入阈值 ≈ 任务瞬态需求（默认参数约 1.8 GB）+ `--gpu-reserve-mb`（默认 1024）≈ **2.9 GB** < 3.9 GB 空闲，故默认双并发可正常运行；任务完成后空闲显存应回升（见 §7.2）。

### 6.6 不同 GPU 拓扑的启动示例

**A10 24GB 单卡（默认，见 §6.1）**

**T4 16GB 单卡：**

```bash
  ... qwen-asr-serve /models/Qwen3-ASR-1.7B ... \
    --gpu-memory-utilization 0.55 --max-num-batched-tokens 8192
# 单并发场景可用 0.60
```

**P4 8GB（仅短音频 ≤10min）：**

```bash
  ... qwen-asr-serve /models/Qwen3-ASR-1.7B ... \
    --gpu-memory-utilization 0.35 --gpu-reserve-mb 512 \
    --max-concurrent-tasks 1 --max-num-batched-tokens 8192
```

**两卡（vLLM 独占 GPU0 用满 0.90，扩展在 GPU1）：**

```bash
docker run -d --name qwen3-asr --restart unless-stopped \
  --gpus '"device=0,1"' --shm-size 8g -p 8000:80 \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 \
  -v /data/models:/models:ro \
  qwen3-asr-offline:cu128-app \
  qwen-asr-serve /models/Qwen3-ASR-1.7B --served-model-name qwen3-asr \
    --host 0.0.0.0 --port 80 \
    --forced-aligner /models/Qwen3-ForcedAligner-0.6B \
    --diarizer /models/pyannote-speaker-diarization-community-1 \
    --aligner-device cuda:1 --diarizer-device cuda:1 \
    --gpu-memory-utilization 0.90 \
    --max-num-batched-tokens 8192
```

**两卡参考配置（执法记录仪场景，含说话人调优）：**

```bash
docker run --security-opt seccomp=unconfined -d --name qwen3-asr \
  --restart unless-stopped \
  --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=0,1 \
  --shm-size 8g -p 8000:80 \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 \
  -v /data/models:/models:ro \
  qwen3-asr-offline:cu128-app \
  qwen-asr-serve /models/Qwen3-ASR-1.7B --served-model-name qwen3-asr \
    --host 0.0.0.0 --port 80 \
    --forced-aligner /models/Qwen3-ForcedAligner-0.6B \
    --diarizer /models/pyannote-speaker-diarization-community-1 \
    --diarization-min-speakers 2 \
    --diarization-clustering-threshold 0.5 \
    --aligner-device cuda:1 --diarizer-device cuda:1 \
    --gpu-memory-utilization 0.90 \
    --max-num-batched-tokens 8192
```

> 说明：该拓扑用旧版 Docker 的 `--runtime=nvidia` + `NVIDIA_VISIBLE_DEVICES` 写法
> （Docker ≥19.03 可用 `--gpus '"device=0,1"'`，见本节末）。
>
> **此配置有三点建议调整**（详见 `docs/diarization-tuning-guide.md`）：
>
> 1. `--diarization-min-speakers 2` 未配上界 → 单人独白会被**强行劈成两类**。
>    人数固定时补 `--diarization-max-speakers 2`；人数不定则去掉下限，改由请求级参数指定。
> 2. `--diarization-clustering-threshold 0.5` **必须先确认生效**：
>    `docker logs qwen3-asr 2>&1 | grep -E "聚类阈值"`
>    出现"聚类阈值已覆写（生效机制: …）"才算生效；出现"应用失败"则该参数无效，
>    正按管线默认阈值运行。即便生效也建议 A/B 确认方向（调低更倾向拆分）。
> 3. **当前未启用 CAM++**（`--diarizer-embedding` 默认 `wespeaker`），中文声纹区分
>    能力受限。若说话人误合并，按调优指南依次启用 `campplus` 并加
>    `--diarization-min-cluster-size 3`（后者解决"发言少的一方被整簇吞掉"，
>    调 threshold 无法解决该问题）。启用后日志确认：
>    `docker logs qwen3-asr 2>&1 | grep -E "CAM\+\+|聚类超参"`

**三卡（各自独占，显存互不竞争）：**

```bash
  --gpus '"device=0,1,2"' \
  ... --aligner-device cuda:1 --diarizer-device cuda:2 ...
```

**四卡（ASR 双卡张量并行 + 对齐/说话人各独占一卡，吞吐最高）：**

```bash
docker run -d --name qwen3-asr --restart unless-stopped \
  --gpus '"device=0,1,2,3"' --shm-size 8g -p 8000:80 \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 \
  -e OMP_NUM_THREADS=8 \
  -v /data/models:/models:ro \
  qwen3-asr-offline:cu128-app \
  qwen-asr-serve /models/Qwen3-ASR-1.7B --served-model-name qwen3-asr \
    --host 0.0.0.0 --port 80 \
    --tensor-parallel-size 2 \
    --forced-aligner /models/Qwen3-ForcedAligner-0.6B \
    --diarizer /models/pyannote-speaker-diarization-community-1 \
    --aligner-device cuda:2 --diarizer-device cuda:3 \
    --max-num-batched-tokens 8192
```

要点：

- GPU 0/1：vLLM 张量并行跑 ASR（权重/KV cache 各占 ~21.6GB@0.90，KV cache 容量翻倍）。注意 **`--api-server-count > 1` 不受支持**（启动即拒绝），ASR 扩容只能走张量并行
- GPU 2：aligner 独占；GPU 3：diarizer 独占——扩展不在 vLLM 卡上，**无需传 `--gpu-memory-utilization`**（自动注入 0.70 仅在扩展与 vLLM 同卡时触发，此时 vLLM 用满默认 0.90）
- 调度器按设备独立准入，对齐/说话人互不挤占；此拓扑下建议实测后将 `--max-concurrent-tasks` 提到 3~4（同组件跨任务因进程级锁仍串行，收益递减）
- `OMP_NUM_THREADS` 取核数 1/4 左右（32 核给 8），防多任务 VBx 聚类抢空 CPU 饿死引擎
- A10 间无 NVLink 时张量并行走 PCIe 有通信开销；1.7B 模型 TP=2 的收益主要在 KV cache 翻倍（并发吞吐），建议实测对比单/双卡吞吐后再定

**四卡全 T4（16GB）变体：**

```bash
  --gpus '"device=0,1,2,3"' \
  ... qwen-asr-serve /models/Qwen3-ASR-1.7B ... \
    --tensor-parallel-size 2 --dtype float16 \
    --aligner-device cuda:2 --diarizer-device cuda:3 \
    --max-num-batched-tokens 8192
```

与 A10 四卡的差异：

- **必须加 `--dtype float16`**：T4 为 Turing 架构（SM 7.5），不支持 bfloat16；Qwen3-ASR-1.7B 权重为 bf16，不显式指定时 vLLM 虽会自动降 fp16 并打 warning，显式声明可避免歧义
- vLLM 两张 T4 各占 0.90 × 16GB ≈ 14.4GB（fp16 权重 ~3.5GB，KV cache 空间充足），无需传 `--gpu-memory-utilization`；单卡拓扑的 0.55 不适用于此分离拓扑
- GPU 2/3 独占 16GB 跑 aligner/diarizer 绰绰有余（常驻 + 瞬态合计 <3GB），准入校验宽松
- T4 算力约为 A10 一半（fp16 ~65 vs ~125 TFLOPS），且无 NVLink，TP=2 的 PCIe 通信开销占比更大；1 小时音频端到端耗时约为 A10 单卡的 1.5~2 倍，`speakerSummary` 等结果不受影响
- 若实测 TP=2 通信开销过大，可退化为「T4×1 跑 ASR（gmu 0.55 同卡扩展）+ 其余三卡另部署实例」的分片方案（按请求分流的水平扩展）

**旧版 Docker（<19.03，无 `--gpus`）GPU 参数兼容：**

`--gpus` 由 Docker 19.03 引入。目标机 Docker 低于 19.03（如 18.09）时，用 nvidia-docker2 时代的等价写法——把 `--gpus '"device=0,1,2,3"'` 替换为：

```bash
  --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=0,1,2,3 \
```

- `NVIDIA_VISIBLE_DEVICES` 按 nvidia-smi 顺序编号，容器内映射为 cuda:0~3，`--aligner-device` 等参数无需改动
- 前置：`docker info | grep -i runtimes` 应含 `nvidia`；缺失时确认 `nvidia-container-runtime` 二进制存在，并在 `/etc/docker/daemon.json` 注册：

```json
{ "runtimes": { "nvidia": { "path": "nvidia-container-runtime", "runtimeArgs": [] } } }
```

  后 `systemctl restart docker`
- 验证（离线可用）：`docker run --rm --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=0,1,2,3 qwen3-asr-offline:cu128-app nvidia-smi` 应列出全部目标卡
- 注意：若 Docker ≥19.03 报 `could not select device driver "" with capabilities: [[gpu]]`，是**未装 nvidia-container-toolkit** 而非版本不支持，安装后继续用 `--gpus` 即可
- `docker load` 加载本镜像 tar 在 18.x 上兼容（save/load 格式早已定型），不受影响

**指定 ASR 用哪张卡（`--asr-devices`，不依赖 `--gpus` 列表顺序）：**

容器内 vLLM 固定占 `CUDA_VISIBLE_DEVICES` 顺序下的 `cuda:0`；而 Docker（nvidia-container-runtime）会把 `--gpus '"device=2,0,1"'` 的设备列表重排为升序（容器内编号仍与宿主机一致），直接在容器上覆写 `CUDA_VISIBLE_DEVICES` 又会被 toolkit 以"与 `NVIDIA_VISIBLE_DEVICES` 顺序不一致"拒绝启动（prestart hook 失败）。改用服务端 `--asr-devices`：进程在**初始化 CUDA 之前**重写**进程内** `CUDA_VISIBLE_DEVICES` 为「ASR 卡在前、其余卡按原序」，并把 `--aligner-device` / `--diarizer-device` 显式传入的 `cuda:N` 从容器原始编号（`--gpus` 可见顺序，即容器内 `nvidia-smi` 编号）映射到重排后的新编号；未传扩展设备时默认跟随重排后的 vLLM 主设备（`cuda:0` = ASR 首卡）。

- 三卡：ASR=卡2、对齐=卡0、说话人=卡1
  ```bash
  --gpus '"device=0,1,2"' ... \
    --asr-devices 2 --aligner-device cuda:0 --diarizer-device cuda:1
  ```
  进程内 `CUDA_VISIBLE_DEVICES=2,0,1`：vLLM=`cuda:0`(物理2)，aligner=`cuda:1`(物理0)，diarizer=`cuda:2`(物理1)
- 四卡：ASR=卡2,3（TP=2）、对齐=卡0、说话人=卡1
  ```bash
  --gpus '"device=0,1,2,3"' ... \
    --asr-devices 2,3 --tensor-parallel-size 2 \
    --aligner-device cuda:0 --diarizer-device cuda:1
  ```
  进程内 `CUDA_VISIBLE_DEVICES=2,3,0,1`：vLLM=`cuda:0`/`cuda:1`(物理2/3)，aligner=`cuda:2`(物理0)，diarizer=`cuda:3`(物理1)
- `--asr-devices` 的卡数必须等于 `--tensor-parallel-size`（缺省 1），不一致启动即报错；扩展设备编号越界或不在容器可见列表中也启动即报错；不传则完全不重排（旧行为）。
- `--gpus` 需包含全部要用的卡（`--asr-devices` 不能凭空引入容器外设备）；启动日志可见 WARNING `GPU 重排（--asr-devices …）：容器原始可见 […] → 进程内 CUDA_VISIBLE_DEVICES=…`，验证：`docker exec qwen3-asr sh -c 'echo $CUDA_VISIBLE_DEVICES'`。
- **可见卡列表探测顺序**（部分环境只设置 `NVIDIA_VISIBLE_DEVICES`，不注入 `CUDA_VISIBLE_DEVICES`，如旧 nvidia runtime / 某些 compose GPU 预留写法）：① 容器 `CUDA_VISIBLE_DEVICES` → ② `NVIDIA_VISIBLE_DEVICES`（数字列表，宿主机物理号）→ ③ `nvidia-smi --query-gpu=index` 枚举（`all` 或均未设）；回退到 ②/③ 时进程内同时设置 `CUDA_DEVICE_ORDER=PCI_BUS_ID` 固定物理卡号映射。三者都取不到时启动报错，可在 compose `environment` 显式加 `CUDA_VISIBLE_DEVICES`（须与 `NVIDIA_VISIBLE_DEVICES` 同序/同集合，否则被 toolkit 拒绝）。
- **编号一律是容器内编号**：若只给容器挂载部分卡（如 `device_ids: ["2","3"]` / `NVIDIA_VISIBLE_DEVICES=2,3`），宿主机物理卡 2、3 在容器内会被**重新编号**为 `cuda:0`、`cuda:1`；`--asr-devices`、`--aligner-device`、`--diarizer-device` 以及手动设置的 `CUDA_VISIBLE_DEVICES` 都要写容器内编号（`0`/`1`），不要写宿主机物理号 `2`/`3`（否则 `CUDA_VISIBLE_DEVICES=2,3` 在容器内越界，`--asr-devices` 会因设备不在列表中报错）。

### 6.7 关闭扩展功能（纯 vLLM 模式）

```bash
  ... qwen-asr-serve /models/Qwen3-ASR-1.7B --served-model-name qwen3-asr \
    --host 0.0.0.0 --port 80 \
    --forced-aligner "" --diarizer ""
```

此时不加载扩展模型、不注入 gpu_memory_utilization、不安装钩子，行为与纯 vLLM 一致（vLLM 可用满默认 0.90 显存），仅提供标准转写。

### 6.8 接口鉴权与上传限制

#### 6.8.1 API Key（可选）

默认**不启用鉴权**。如需限制同网络内的其他容器或未授权客户端调用，设置环境变量：

```bash
-e ASR_API_KEY='请替换为至少32位随机字符串'
```

设置后，所有 `POST /v1/audio/transcriptions` 请求必须携带：

```http
Authorization: Bearer <ASR_API_KEY>
```

示例：

```bash
curl -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -H "Authorization: Bearer $ASR_API_KEY" \
  -F "file=@test.wav" \
  -F "model=qwen3-asr" \
  -F "response_format=json" \
  -F "timestamp_granularities[]=segment"
```

行为：

| `ASR_API_KEY` | 请求头 | 结果 |
|---|---|---|
| 未设置或为空 | 任意 | 匿名放行，行为与旧版本一致 |
| 已设置 | 缺失 / 错误 | `401`，`invalid_api_key` |
| 已设置 | 正确 | 正常转写 |

说明：

- 仅保护转写端点；`/v1/models`、`/health`、`/health/detail` 不需要鉴权。
- 使用 `hmac.compare_digest` 恒定时间比较，避免时序侧信道。
- 建议使用 32 位以上随机值，并通过 Docker secret / 环境变量注入，不要写进镜像。
- 未启用鉴权时，不要将 `8000` 端口直接暴露到办公网或公网。

#### 6.8.2 上传大小限制

`--max-audio-bytes` 同时约束两条音频入口：

| 入口 | 超限行为 |
|---|---|
| `multipart/form-data` 的 `file` | 按 1MB 分块读取，累计超过上限立即返回 `413`，不会完整读入内存 |
| `audio_url` 远程下载 | 流式下载超过上限立即中止，返回 `400` |

默认 `524288000`（500MB）；如需限制上传体积可显式调小（例如部署侧 Compose 设为 `--max-audio-bytes 104857600`，即 100MB）：

```text
--max-audio-bytes 104857600
```

前置 nginx 时，`client_max_body_size` 必须 **大于等于** 该值，否则请求会在到达服务前被 nginx 以 413 拒绝（见 §10）。

---

## 7. 服务验证

### 7.1 日志检查

```bash
docker logs qwen3-asr 2>&1 | grep -iE "error|401|403|connectionerror" || echo "日志干净"
docker logs qwen3-asr 2>&1 | grep -iE "aligner|diarizer" | tail -5
# 预期：扩展模型加载成功、无任何网络错误（离线部署不应出现 ConnectionError）
docker logs qwen3-asr 2>&1 | grep -i "gpu-memory-utilization\|自动注入"
# 预期（单卡默认拓扑）：可见自动注入 0.70 的 WARNING 日志
docker logs qwen3-asr 2>&1 | grep "max_num_batched_tokens"
# 预期：Chunked prefill is enabled with max_num_batched_tokens=8192

# campplus 模式下确认 CAM++ 注入成功（启用 --diarizer-embedding campplus 时）：
docker logs qwen3-asr 2>&1 | grep "CAM++"
# 预期：CAM++ 注入完成（生效机制: 加载后组件替换）: embedding=CAM++(192 维, ...)
```

> 日志中的 `Repo id must be in the form 'repo_name'...` ERROR 行是 vLLM 对本地路径加载的正常回退日志，**无害可忽略**。

### 7.2 健康检查

```bash
curl http://localhost:8000/health/detail
```

响应示例：

```json
{
  "status": "ok",
  "extensionModelsLoaded": true,
  "runningTasks": 0,
  "queuedTasks": 0,
  "maxConcurrentTasks": 2,
  "gpuReserveMb": 1024,
  "devices": [
    {"device": "cuda:0", "role": "vllm+aligner+diarizer", "freeVramMb": 3890, "totalVramMb": 23028}
  ]
}
```

> - `freeVramMb` 是 vLLM 预分配后的剩余值，**偏低是正常态**（vLLM 启动即按 gmu 比例占住显存），不代表异常。
> - **fix3 验证要点**：segment 任务完成后 `freeVramMb` 应**回升**到 ~3.8GB 左右；若长期停在 ~2.4GB 且 `queuedTasks` 持续 > 0，说明镜像是旧的（未含 fix3），按 §2 处理。

### 7.3 端到端转写验证

**方式一：宿主机 curl（宿主机有 curl 即可）**

```bash
curl -s http://localhost:8000/v1/audio/transcriptions \
  -F "model=qwen3-asr" \
  -F "file=@test.wav" \
  -F "timestamp_granularities[]=segment" \
  -F "response_format=json"
```

**方式二：容器内一行式请求（目标机宿主机无 Python 环境时，实测可用）**

```bash
# 生成 10 秒测试音频（440Hz 正弦波，返回 text 为空属预期——非语音）
docker exec qwen3-asr python3 -c "
import numpy as np, soundfile as sf
sr = 16000
t = np.arange(int(sr*10)) / sr
sf.write('/tmp/t10s.wav', (0.1*np.sin(2*np.pi*440*t)).astype(np.float32), sr)
"

docker exec qwen3-asr python3 -c "
import requests
with open('/tmp/t10s.wav','rb') as f:
    r = requests.post('http://127.0.0.1:80/v1/audio/transcriptions',
        files={'file': ('t.wav', f)}, data={'model': 'qwen3-asr'}, timeout=120)
print(r.status_code, r.text[:300])
"
# 预期：200 {"text": ""}（正弦波非语音，空文本属正常；重点是 200 且秒回）
```

**方式三：容器内执行示例脚本**

```bash
docker cp test.wav qwen3-asr:/tmp/test.wav
docker exec qwen3-asr python3 /data/shared/Qwen3-ASR/examples/example_segment_api.py \
  --file /tmp/test.wav --base-url http://localhost:80
```

> 注意容器内端口是 **80**（不是宿主机映射的 8000）。

### 7.4 切分质量验证（本版新增，升级后必做）

本版改动了切分机制（§2.5），部署后建议对一条真实音频做三项校验，确认效果符合预期。

**校验 1：拼接无损**（`segments[].text` 拼接应等于 `text` 全文字段）

```bash
docker exec qwen3-asr python3 -c "
import json, requests
r = requests.post('http://127.0.0.1:80/v1/audio/transcriptions',
    files={'file': open('/tmp/test.wav','rb')},
    data={'model':'qwen3-asr','timestamp_granularities[]':'segment'}, timeout=900)
d = r.json()
joined = ''.join(s['text'] for s in d['segments'])
print('段数       :', len(d['segments']))
print('全文长度   :', len(d['text']))
print('拼接长度   :', len(joined))
print('拼接无损   :', joined == d['text'])
"
```

预期：`拼接无损 : True`。若为 `False`，说明存在兜底块（见校验 3）或对齐异常，请记录段数与首尾差异后反馈。

**校验 2：段数与最长段**（确认标点切分生效，不再出现超长段）

```bash
docker exec qwen3-asr python3 -c "
import json, requests
r = requests.post('http://127.0.0.1:80/v1/audio/transcriptions',
    files={'file': open('/tmp/test.wav','rb')},
    data={'model':'qwen3-asr','timestamp_granularities[]':'segment'}, timeout=900)
d = r.json()
segs = d['segments']
n_punct = sum(1 for c in d['text'] if c in '。！？；.!?;\n')
mx = max((s['end']-s['start'] for s in segs), default=0)
print('全文句末标点数 :', n_punct)
print('实际段数       :', len(segs))
print('最长段时长(s)  :', round(mx, 3))
"
```

判读：

- **段数接近句末标点数量级** → 标点切分正常生效；
- **段数远小于标点数，且最长段接近 30s**（`--max-segment-seconds` 默认值）→ 异常，反馈排查；
- **最长段接近 180s** → 命中 §12 的已知局限（粗段内部无标点），属预期，可忽略或按 §12 处理。

**校验 3：兜底块触发情况**（看是否有对齐块回退到粗粒度兜底）

```bash
docker logs qwen3-asr 2>&1 | grep -E "粗粒度兜底|未被 item 覆盖"
```

- 无输出 = 所有对齐块均正常，无需关注；
- 有输出 = 存在兜底块，日志含块序号与时间区间（如 `块 3 对齐产出空 items，走粗粒度兜底（文本长度 128，区间 [540.00s, 720.00s)）`）。偶发属正常容错（§8.3.2）；**频繁出现**说明 aligner 在该批音频上不稳定，建议记录并反馈。

> 说话人识别相关验证（CAM++ 注入、人数约束、聚类阈值是否生效）见
> `docs/diarization-tuning-guide.md` 第 4 节。

---

## 8. API 接口文档

### 8.1 端点

`POST /v1/audio/transcriptions`（multipart/form-data，OpenAI 兼容扩展）

请求头：

```http
Authorization: Bearer <ASR_API_KEY>   # 仅当服务端设置了 ASR_API_KEY 时必填
```

### 8.2 请求参数

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `model` | string | 是 | 模型名，须匹配 `--served-model-name`（默认 `qwen3-asr`） |
| `file` | file | 二选一 | 音频文件（multipart 文件部分） |
| `audio_url` | string | 二选一 | 音频 HTTPS URL（大文件推荐；服务端流式下载，受 SSRF 校验：仅 https、拒绝内网/环回/链路本地地址） |
| `language` | string | 否 | 语言码（`zh`/`en`）或语言名（`Chinese`）；缺省自动检测 |
| `prompt` | string | 否 | 上下文提示（映射到 ASR context，如专有名词、领域词汇）；**热词配置与批量转写见 `docs/hotword-api-guide.md`** |
| `timestamp_granularities[]` | string[] | 否 | 含 `segment` 时启用**扩展管线**（segment 时间戳 + 说话人识别）；`word` 粒度 v1 不支持（返回 400） |
| `response_format` | string | 否 | `json`（默认）/ `text` / `verbose_json`；**segment 模式固定 json**，配 text/verbose_json 返回 400 |
| `min_speakers` | int | 否 | 说话人数下限（透传 pyannote，仅 segment 模式有效）；**未传时回退服务级默认 `--diarization-min-speakers`**（§6.3） |
| `max_speakers` | int | 否 | 说话人数上限（透传 pyannote，仅 segment 模式有效）；**未传时回退服务级默认 `--diarization-max-speakers`**（§6.3） |

> 上传文件与 `audio_url` 下载均受 `--max-audio-bytes` 限制；上传超限返回 `413`，URL 下载超限返回 `400`（§6.8.2）。

**两种模式**：

| 模式 | 触发条件 | 响应 |
|---|---|---|
| **segment 扩展模式** | `timestamp_granularities[]=segment` + `response_format=json` | 自定义结构（见 §8.3），含时间戳 + 说话人 |
| **标准 OpenAI 模式** | 不带粒度参数 | OpenAI 标准响应（`{"text": ...}`，无 speaker 字段） |

> 注意：OpenAI 规范中 `segment` 粒度配 `verbose_json` 返回无说话人的标准 segments；本服务将 `segment` 粒度定义为"segment + 说话人扩展"语义，属产品决策，与 OpenAI 客户端的默认行为存在差异。

支持的语言（30 种）：Chinese、English、Cantonese、Arabic、German、French、Spanish、Portuguese、Indonesian、Italian、Korean、Russian、Thai、Vietnamese、Japanese、Turkish、Hindi、Malay、Dutch、Swedish、Danish、Finnish、Polish、Czech、Filipino、Persian、Greek、Romanian、Hungarian、Macedonian。

### 8.3 segment 模式响应格式

```json
{
  "language": "zh",
  "duration": 12.345,
  "text": "识别出的完整文本内容...",
  "processTime": 5.678,
  "segments": [
    {
      "start": 0.0,
      "end": 2.5,
      "text": "分段文本",
      "speaker": "SPEAKER_00"
    }
  ],
  "speakerSummary": {
    "speakerCount": 2,
    "speakers": [
      {"id": "SPEAKER_00", "totalDuration": 8.5, "segmentCount": 3}
    ]
  }
}
```

| 字段 | 说明 |
|---|---|
| `language` | 检测/指定的语言码 |
| `duration` | 音频总时长（秒） |
| `text` | 完整转写文本 |
| `processTime` | 服务端处理耗时（秒） |
| `segments[].start/end` | 段级时间戳（秒，强制对齐产出，按 start 升序） |
| `segments[].speaker` | 该段**主导说话人**；口径随归属模式不同（见下表），无法判定时为 `null` |
| ~~`segments[].speakers`~~ | 该段出现过的说话人列表；**当前 API 响应已隐藏该字段**（内部投票/摘要计算不变，保留 `speaker` 与 `speakerSummary`；恢复见 `middleware.py` 的 `include_segment_speakers`） |
| `speakerSummary.speakerCount` | 识别出的说话人总数 |
| `speakerSummary.speakers[].totalDuration` | 该说话人累计发言时长（秒）；`speaker=null` 的段时长不归属任何人，ΣtotalDuration 可能 < duration |
| `speakerSummary.speakers[].segmentCount` | 该说话人的主导段数 |

#### 8.3.1 说话人归属双模式（`--speaker-attribution`）

`speaker` / `speakers` 两字段在两种归属模式下**统计口径不同**（结构兼容，语义有差异）：

| 字段 | `word` 模式（默认） | `segment` 模式 |
|---|---|---|
| `segments[].speaker` | 段内**词归属**的 speaker（hybrid 切分模式按词归属切分，段内理论全同人；punctuation 切分模式不按说话人切分，取段内词数最多者，并列取 id 字典序最小者） | 段区间与 diarization 片段重叠时长最大的说话人（段级投票） |
| `segments[].speakers` | 段内**词归属**出现过的 speaker 去重集合（按词数降序、id 升序） | 段区间重叠 ≥ 0.1s 的说话人（升级前行为不变） |

**word 模式行为变化**（相对 segment 模式）：

- **快速交锋正确切分**（仅 hybrid 切分模式，§8.3.3）：两人换人间隙小于间隙切分阈值（无句末标点处现行默认 2.0s）时，间隙规则不切分、segment 模式会把两人合进同一 segment 并整段归给主导者（句末标点处除外）；word 模式按词归属在说话人变化点切分（不受标点影响，无标点处照切），A 的词归 A、B 的词归 B，`totalDuration` 精度提升到词粒度。punctuation 切分模式下说话人变化不切分，句中快速换人合入同一 segment（归属见上表）；
- **同人自然停顿聚合**（仅 hybrid 切分模式）：同人相邻段间隙 < `--speaker-merge-gap` 且间隙内无其他说话人的 diarization 片段（短插话保护，阈值 0.3s）时二次聚合为一段；聚合**不跨越句末标点硬边界**（§8.3.3）；**默认参数（gap 2.0 / merge_gap 2.0）下聚合不再触发**（间隙切分需 ≥ 2.0s 与合并条件 < 2.0s 互斥，硬边界/段长/异人边界均不可合并）——无标点同人停顿 < 2.0s 本就不切分，无需聚合愈合；仅显式配置 merge_gap 大于 gap 阈值时聚合生效；`--speaker-merge-gap 0` 关闭聚合；
- **洞填充**：词时间中点未落入任何 diarization 片段（漏检/间隙/幻觉词）时按时间邻近性插值推断归属；diarization 整段漏检时该区间 speaker=null；
- **精度预期**：换人点附近个别词可能错归属——切分精度受 diarization 边界误差（典型 ±0.5s 量级）与重叠语音区词中点投票固有误差限制。word 模式是粒度改进，不承诺词级全对。

**回退到旧行为**：以 `--speaker-attribution segment` 启动可回退归属口径（段级投票）；切分规则（标点感知，§8.3.3）两种归属模式一致——上一代切分回退 `--segment-split-mode hybrid`，完整 pre-punct 旧行为回退组合为 `--punctuation-split off --segment-gap-threshold 0.8`（逐块容错与粗段兜底仍生效，见下节）。

#### 8.3.2 对齐逐块容错与粗段兜底（两种模式均生效）

长音频按 180s 分块对齐，单个对齐块异常**不再导致整请求 500，也不再丢失该块文本**。触发兜底的情形有三类：

| # | 触发条件 | 兜底行为 |
|---|---|---|
| 1 | 整批对齐抛异常（OOM / GPU 报错） | 批内全部块走粗粒度兜底 |
| 2 | **单块返回空 items**（不抛异常） | 该块走粗粒度兜底——此前这类块会成为"孤儿文本"：进全文但无时间戳，也不产出独立段，表现为"能听清的语句在结果里找不到对应 segment 段" |
| 3 | 对齐结果合并后，某文本块未被任何 item 时间戳覆盖（覆盖率双保险） | 该块补进兜底（块索引去重，防重复） |

兜底段特征：

- 兜底块的文本按**块内句末标点**切分为多段（本版改进；此前整块只产出 1 段），各段 `start`/`end` 按字符偏移在块区间上线性分摊，speaker 按该子区间投票；
- 所有对齐块全部失败但 ASR 文本正常时，每个非空文本块按上述方式产出粗段（而非返回空 segments）；
- 正常段与粗段混合产出时 `segments[]` 仍按 `start` 全局升序，粗段不与任何段合并；
- 每次兜底都会输出 WARNING 日志（块序号 + 时间区间，第 2 类还含文本长度），可用 §7.4 校验 3 检索 `粗粒度兜底` / `未被 item 覆盖` 定位。

**精度限制**：

- 兜底段的**时间戳是按字符偏移线性估算**的（非对齐实测值），因此段级时间点仅供参考，不适合做逐字级定位；
- 兜底段整段时长计入投票主导的 speaker，次要说话人时长被吞掉——`totalDuration` 失真幅度大于正常段；本版按标点切分后单一兜底段变短，失真幅度相应下降；
- 兜底块内**完全没有**句末标点时仍为整块一段（最长 180s），见 §12。

**范围**：本容错仅覆盖对齐环节；ASR 分块生成异常仍按现状整请求失败（返回 500）。

#### 8.3.3 segment 切分规则（标点感知，双模式）

segment 切分利用 ASR 文本自带的句末标点，切分维度由 `--segment-split-mode` 决定（两种归属模式均生效）。

> **本版核心变化（§2.5）**：切点**直接由全文文本扫描得出**，不再通过对齐 token
> 序列推导。标点切分因此不再受对齐器输出质量影响——单个 token 匹配失败只会
> 损失它自己的时间锚点，不会导致整份音频的标点切分失效。

**punctuation 模式（默认）**——只按标点与段长切分：

| # | 切分条件 | 说明 |
|---|---|---|
| 1 | 句末标点硬边界 | **扫描全文**：句末标点连续串（`。！？；.!?;` 及换行）**及其后空白**之后落切点 → **恒切分，无视时间间隙**；`--punctuation-split off` 时关闭。**ASCII `.` 在 `--period-split-rule smart`（默认）下须先通过智能规则**（非小数、点后不是 ASCII 字母/数字、点前词不在缩写表，§2.7）；`legacy` 恢复"见点就切" |
| 2 | 段长 > `--max-segment-seconds` | 默认 30s 强切——**punctuation 模式下唯一的非标点切分来源**。触发强切的 item 为**极短语气词**（去标点后 ≤2 字且首字为 `吧呢吗啊呀哦嘛啦哇呗咯哟哈嘞呐咦喽`）时**延后一次**切分，把语气词并入前段（段长最多超出 2s），避免 `--max-segment-seconds` 恰好切在"…二十个是" \| "吧？" 之间 |
| 3 | 跨对齐失败块边界 | 兜底块（§8.3.2）的字符区间边界**强制切分**——正常段不横跨兜底块文本（两模式均生效） |

- **静音间隙与句中说话人变化均不触发切分**：一句话只要没有句末标点就不会被拆开（直接修复"一句话被拆成两段"）；代价是句中快速换人（无标点）时两人合入同一 segment，`speaker` 由段内词归属投票决定、`speakers` 为去重集合（§8.3.1）；
- **逗号/顿号不是切分点**：`，、,` 保留段内，符合"一句话一个分段"；
- **段长强切遇语气词延后**：30s 边界恰好落在"吧？""呢？"这类极短语气词之前时（实测："…二十个是" \| "吧？" 两段、中间无标点），该语气词并入前段，切点落到它之后，段长允许超出 `--max-segment-seconds` 最多 2s；硬边界（粗段/失败块）与间隙触发的切分不延后。调参常量在 `qwen_asr/service/pipeline.py` 的 `_TAIL_PARTICLES` / `_TAIL_PARTICLE_DEFER_SECONDS`，回滚时清空白名单即可；
- **ASCII 句点不是无条件切分点**（`--period-split-rule smart`）：`3.14` / `1.2.3` / `Mr. Smith` / `No. 5` / `U.S.A.` / `www.example.com` 不再被切碎；中文之间无空格的 `戊.己` 仍切（旧行为）；缩写表有限，未收录缩写仍会切（§12）；
- ASR 不输出标点时全部边界按段长兜底（30s）处理。

**hybrid 模式（上一代 punct 行为）**——标点 + 间隙 + 说话人三维混合：

| # | 切分条件 | 说明 |
|---|---|---|
| 1 | 句末标点硬边界 | 同 punctuation 模式条件 1 |
| 2 | 无句末标点处静音间隙 ≥ `--segment-gap-threshold` | 默认 **2.0s**（含边界值）；**仅此模式生效** |
| 3 | 段长 > `--max-segment-seconds` | 默认 30s 强切 |
| 4 | word 模式说话人变化 | 不受标点影响，无标点处照切；同人二次聚合（§8.3.1）亦仅此模式生效 |

- **无标点间隙阈值 2.0s 语义**：句中 0.8~2.0s 自然停顿（无句末标点）不再切碎，长静音（≥ 2.0s）仍切分；ASR 不输出标点时全部边界按 2.0s 处理；
- **同人聚合不跨越标点硬边界**：word 模式二次聚合遇句末标点硬边界不合并。

**段文本构成**（本版改为"划分"，两种归属模式与两种切分模式均适用）：

段文本即全文的原样切片 `full_text[c_start:c_end]`——切点落在句末标点连续串及其后空白之后，因此：

- **句末标点连同其后空白一并归入前一段**：连续句末标点（如"？！"）完整保留在前段末尾；
- **末段延伸至全文末尾**：尾部句末标点天然含在末段内，不再需要独立的"尾部追加"逻辑；
- **兜底块文本不进入正常段**：兜底块的字符区间边界强制切分（条件 3），其文本与标点只出现在兜底段自身，不会被前一段吞掉造成重复；
- **拼接无损由构造保证**：相邻区间的字符首尾相接且整体覆盖全文，故按 `start` 排序后
  `"".join(segments[].text) == text` **恒成立**，不再依赖词文本匹配成功与否。
  唯一的例外是"对齐 item 文本完全不在全文中"的退化场景（此时段文本退化为 item 文本拼接）。

**回退与降级**：

- 句中静音间隙/说话人变化导致的拆段 → 默认 punctuation 模式已消除；若仍出现，检查启动命令是否显式配置了 `--segment-split-mode hybrid`（误配置回退了行为）；
- 线上标点误切（英文缩写句点、小数被切，见 §12）→ 当前版本默认 `--period-split-rule smart` 已修复；仍误切时可用 `--punctuation-split off` 整体关闭标点切分（纯间隙切分，阈值仍 2.0s，无需降级版本）；
- 完整 pre-punct 旧行为 → `--punctuation-split off --segment-gap-threshold 0.8`（此组合下 word 模式同人聚合恢复旧活性）；
- ~~对齐词文本匹配失败 → 整体回退为 30s 均匀粗块~~ —— **本版已取消该回退**：切点由文本扫描独立决定，单 token 失配不再影响标点切分；`--segment-split-mode hybrid` 也无需再为"缩写密集内容"显式配置。

### 8.4 错误响应

OpenAI 风格 `{"error": {"message": ..., "type": "invalid_request_error", ...}}`，常见 400 场景：

- `file 与 audio_url 必须提供且只能提供其中之一`
- `segment 时间戳粒度与 response_format=text 不兼容`（segment 模式固定 json）
- `timestamp_granularities 含 word（v1 不支持）`
- `音频时长 XXXs 超过上限 3600.0s`
- `audio_url 仅支持 https 协议` / `解析到内网...已拒绝`（SSRF 防护）

### 8.5 长音频同步响应说明

1 小时音频端到端处理（含排队）可达数分钟，**接口是同步阻塞的**：

- 客户端超时须设足够大（示例脚本默认 900s）；
- 中间若有反向代理，必须按 §10 调整 `client_max_body_size` / `proxy_read_timeout`；
- 客户端断连后服务端会尽力取消排队/处理中的任务（释放显存许可）。

---

## 9. 运维操作

| 操作 | 命令 |
|---|---|
| 查看日志 | `docker logs -f qwen3-asr` |
| 查看最近 N 行日志 | `docker logs -f --tail=200 qwen3-asr`（**`--tail` 是双横线**，`-tail` 会报 `unknown shorthand flag: 'a'`） |
| 停止 | `docker stop qwen3-asr` |
| 启动（已创建） | `docker start qwen3-asr` |
| 重启 | `docker restart qwen3-asr` |
| 删除容器 | `docker rm -f qwen3-asr` |
| 更新代码（新镜像） | **只重建 app（推荐）**：`docker build -f docker/Dockerfile-app -t qwen3-asr-offline:cu128-app .`（秒级、无网络；步骤见 `docs/intranet-incremental-build.md`）→ `docker rm -f` 旧容器 → 重新 `docker run`（模型目录不动）；依赖变化才重建 base（`docker/Dockerfile-base`）。**tar 分发**：`docker save qwen3-asr-offline:cu128-app \| gzip > xxx.tar.gz` → 目标机 `docker load` → 重建容器 |
| 更新模型 | 替换 `/data/models` 下对应目录 → `docker restart qwen3-asr`（镜像不动） |
| 回滚 | 保留旧 tar 包 → `docker load` 旧镜像 → 重建容器 |

**长音频处理中判断是否卡死**（CPU/GPU 都空闲但日志 0 tok/s 时）：

```bash
docker stats --no-stream qwen3-asr        # CPU% 接近 0 = 非计算瓶颈
docker exec qwen3-asr top -H -b -n 1 | head -20
nvidia-smi                                 # GPU-Util 0% = 非计算瓶颈
```

若以上均空闲且引擎日志持续 `Running: N reqs` + `0.0 tokens/s` 超过 2 分钟 → 大概率命中 §11 #2，检查是否漏了 `--max-num-batched-tokens 8192`。

---

## 10. 反向代理配置（前置 nginx 时必改）

```nginx
client_max_body_size 500m;   # 必须 >= ASR 的 --max-audio-bytes；默认 1MB 会 413
proxy_read_timeout 900s;     # 长音频端到端耗时（含排队等待）
proxy_send_timeout 900s;
```

> 若部署侧把 ASR `--max-audio-bytes` 调小为 `104857600`（100MB，见 §6.8.2），nginx 的 `client_max_body_size` 必须不小于该值，否则请求到不了服务端，只会看到 nginx 的 413；使用默认 500MB 时保持示例的 `500m`。

---

## 11. 故障排查（实机调试全记录，按严重度排列）

### #1 启动即失败：`nvidia-container-cli: device error: 1: unknown device`

- **现象**：`docker run` 返回容器 ID 但容器停留 `Created` 状态，`docker logs` 为空；
- **原因**：`--gpus '"device=0,1"'` 但机器只有 1 块 GPU——序号 1 不存在；
- **解法**：`nvidia-smi -L` 确认实际卡数，单卡机改 `--gpus '"device=0"'`。

### #2 长音频请求卡死：`Running: N reqs` + `0.0 tokens/s` 持续十几分钟（P0）

- **现象**：上传十几分钟以上的 mp3 后日志吞吐归零、GPU-Util 0%、CPU 空闲，请求永不返回；**短音频正常**（10s 测试请求秒回 200）；
- **原因**：vLLM 默认 `max_num_batched_tokens=2048`，而服务端 180s 音频分块 ≈ 4500 token > 2048，触发多模态拆分 prefill 路径，vLLM 0.14.0 该路径停滞；
- **判别**：容器内发 10s 小请求（§7.3 方式二），正常返回而长音频卡死即为此问题；
- **解法**：启动命令加 `--max-num-batched-tokens 8192`（§6.1 已含）。

### #3 首个请求成功、后续所有请求永久排队（P0，已修复）

- **现象**：第一个 segment 请求 200 OK 正常返回；第二个请求起永久挂起，traceback 停在 `scheduler.py ... await ticket.future`；`/health/detail` 显示 `freeVramMb` 从 ~3.9GB 掉到 ~2.4GB 不回升，`queuedTasks` 持续 ≥ 1；
- **原因**：对齐/说话人前向结束后，PyTorch 缓存分配器把空闲显存块留在自己手里不归还驱动 → 调度器用 `mem_get_info` 实测空闲显存做准入判断，误判"显存不足"（阈值 ≈ 2.9GB > 2.4GB）→ 后续任务全部滞留队列。**假死锁**：缓存块实际可复用，并非真占满；
- **解法**：使用当前 `cu128-app` 镜像（已含该修复：任务收尾、调度许可释放前 `torch.cuda.empty_cache()` 归还空闲块）；
- **应急绕过**（旧镜像不改代码）：启动加 `--gpu-reserve-mb 256` 降低准入阈值——但余量被压缩后大任务有 OOM 风险，仅限临时；
- **验证**：任务完成后 `/health/detail` 的 `freeVramMb` 应回升 ~3.8GB。

### #4 启动报 `TypeError: 'device' must be an instance of 'torch.device', got 'str'`（已修复）

- **原因**：pyannote.audio 4.x 的 `Pipeline.to()` 严格要求 `torch.device` 实例（3.x 两者皆可）；
- **解法**：使用当前 `cu128-app` 镜像（已统一转换 `torch.device(device)`）。

### #5 启动报 `RuntimeError: Cannot add middleware after an application has started`（已修复）

- **原因**：vLLM 0.14.0 `build_app` 末尾的 SageMaker bootstrap 预建中间件栈，后续 `add_middleware` 误判服务已启动；
- **解法**：使用当前 `cu128-app` 镜像（已手动插入 `user_middleware` 并重建栈）。

### #6 其他已知问题速查

| 症状 | 原因 | 解法 |
|---|---|---|
| 启动报 diarizer 加载失败 / 找不到子模型 | 模型目录缺 `segmentation/` / `embedding/` / `plda/` 子目录 | §4 完整性检查，重新解包模型 tar |
| 启动报 "无法从 vLLM init_app_state 捕获 engine_client" | 镜像内代码版本旧 | 换当前 `cu128-app` 镜像（重建 app 即可） |
| 启动报 `--api-server-count > 1` 不支持 | 多 API server 进程无法继承扩展钩子 | 移除该参数；多实例用负载均衡部署多个单 API server |
| segment 请求一直排队不放行 | 显存准入未通过（空闲显存 < 任务需求 + reserve） | 查 `/health/detail` 的 `freeVramMb`；调低 `--gpu-memory-utilization`、`--max-concurrent-tasks` 或分卡部署 |
| 启动即 OOM | gmu 设置过高，扩展模型无显存可用 | 单卡默认拓扑让服务自动注入 0.70；手动指定时参考 §6.6 拓扑表 |
| 上传 1h 音频 413 / 中途断开 | 前置代理 body/timeout 限制，或超过 ASR `--max-audio-bytes` | 先看响应来源：nginx 413 调 §10 `client_max_body_size`；ASR 返回 413 调 `--max-audio-bytes`（§6.8.2） |
| 请求返回 401 `invalid_api_key` | 服务端设置了 `ASR_API_KEY`，但请求未带或带错 `Authorization: Bearer ...` | 补正确请求头；或清空 `ASR_API_KEY` 恢复匿名调用（§6.8.1） |
| 转写示例连接被拒 | base-url 端口不对 | 容器内是 80，宿主机经 `-p` 映射的是 8000 |
| `import torchcodec` 报 `Could not load libtorchcodec`，附 `libavutil.so.57~60 cannot open` + `libtorchcodec_core4.so: undefined symbol: torch_from_blob` | **不是 FFmpeg 缺失**：前几条是 torchcodec 在探测未安装的 FFmpeg 5~8；真正原因是 torchcodec 与 torch 2.9.1 ABI 不匹配（0.13.x 要求 torch≥2.11） | 当前镜像已在 `docker/Dockerfile-base` 固定 `torchcodec==0.9.*`；应急可在容器内 `pip3 install -U "torchcodec==0.9.*"` |
| 启动日志 WARNING `未安装 silero-vad` / `silero-vad 不可用` | 用了不含 silero-vad 的旧镜像，或 base 构建时依赖安装不完整 | 服务仍可用（分块边界自动回退能量法）；请换当前 `cu128-app` 镜像（§5.1 判别） |
| 请求日志 WARNING `silero-vad 推理失败` | VAD 推理异常（模型损坏 / torch 版本不匹配） | 只告警一次并回退能量法，服务不中断；排查可执行 §5.3 冒烟里的 `silero_vad.load_silero_vad()` |
| 请求日志 INFO `音频分块 N 块…能量法回退 b 个`（b > 0） | 目标切点 ±5s 窗口内没有可用停顿（连续语流/强噪声），或 VAD 未命中 | 属预期回退，分块不变量不受影响；若长期 b ≈ 全部块数，检查音频是否为人声（VAD 对纯噪声/合成音不敏感） |
| 英文转写块边界出现 `wordnext` / `.The` 粘连 | 旧镜像各块文本直接用空串拼接 | 当前版本已修复（`join_chunk_texts` 块边界补空格）；升级镜像即可 |
| 日志 ERROR `Repo id must be in the form 'repo_name'` | vLLM 对本地路径加载的正常回退日志 | 无害，忽略 |
| tokenizer 加载 warning（incorrect regex pattern） | 上游 tokenizer 配置提示 | 无害，忽略 |
| `docker logs -f -tail=1000` 报 `unknown shorthand flag: 'a'` | `-tail` 应为 `--tail` | `docker logs -f --tail=1000 qwen3-asr` |
| 日志出现 ConnectionError / 401 | 有组件试图联网（离线环境不通） | 确认 `-e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1` 已传；确认三个模型参数全部传的本地路径 |

---

## 12. 已知限制

- **vLLM 私有 API 耦合**：engine_client 注入钩子依赖 vLLM 0.14.0 的 `init_app_state` 结构，升级 vLLM 必须重新验证。
- **`--max-num-batched-tokens` 下限约束**：必须 ≥ 8192（覆盖 180s 分块的 ~4500 token 单次 prefill），低于该值长音频会触发 §11 #2 的停滞；若未来调大音频分块时长，需同步上调此参数。
- **同步长响应**：1h 音频高并发时队尾任务等待较久，中间代理超时会切断连接（服务端有断连取消，不白算但客户端拿不到结果）。
- **`speaker=null` 语义**：无法判定主导说话人的段，其时长不计入任何 speaker 的 totalDuration。
- **word 归属模式精度上限**：换人点附近个别词可能错归属（受 diarization 边界 ±0.5s 误差限制，见 §8.3.1）；兜底段（§8.3.2）时长整段计入 dominant speaker，本版按标点切分后失真幅度已下降。
- **兜底段时间戳为估算值**（§8.3.2）：兜底块内各段的 `start`/`end` 是按字符偏移在块区间上**线性分摊**的估算值，不是对齐实测值。仅供分段参考，不适合做逐字级定位。
- **兜底块内无标点时仍为整块一段**（§8.3.2）：兜底块内部完全没有句末标点时，仍产出与块等长的单段（最长 180s）。**这是刻意保留的**——再按段长切碎只会把线性估算伪装成精确时间戳，反而误导下游。若确有业务影响，正确方向是让对齐器对兜底块也产出时间戳，而非在切分层切分估算。
- **段文本可能以空白结尾**（§8.3.3）：句末标点之后的空白归入前一段，故段文本可能出现尾部空格（如 `"Hello, world. "`）。这是保证 `"".join(segments[].text) == text` 的必要条件——此前该空白被丢弃，反而导致拼接有损。
- **英文缩写句点误切**（标点切分，§8.3.3）：**当前镜像已修复**（`--period-split-rule smart`）——`Mr. Smith` / `No. 5` / `3.14` / `U.S.A.` / `www.example.com` 不再被切碎。剩余局限：缩写表是有限集合，未收录的缩写（如某些专业缩写）仍会被切开；中文之间无空格的 `戊.己` 仍按句末切（刻意保留旧行为）。需要完全恢复旧行为用 `--period-split-rule legacy`，需要整体关闭标点切分用 `--punctuation-split off`。
  - 已改善项：词内含句点的 token（`U.S.A.`/`3.14`/`0.35`）经对齐清洗为 `USA`/`314`/`035` 后，此前会因全文匹配失败导致**整份音频标点切分失效**；本版改为局部回退，只损失该 token 自身的时间锚点，其余标点切分不受影响。
- **短插话保护区间收窄**（hybrid 切分模式，§8.3.3）：无标点处 0.8~2.0s 间隙不再切分，原"未转写短插话保护"（间隙内他人 turn ≥ 0.3s 阻止合并）在该区间不再触发——间隙里的未转写插话不再以"段间隙"形式保留；保护仍在实际发生的切分（间隙 ≥ 2.0s、标点边界、说话人变化）后的合并判定中生效。punctuation 切分模式下间隙切分整体关闭，保护仅存在于切分后合并判定（不跨标点/失败块边界）。
- **无标点文本段变长**（标点切分，§8.3.3）：ASR 不输出标点时，hybrid 模式全部边界按 2.0s（原 0.8s）切分、punctuation 模式按段长兜底切分，段更长，均受 `--max-segment-seconds` 30s 上限约束。
- **item 文本完全失配时的退化**：若某段的对齐 item 文本在全文里一个都匹配不上（极罕见），该段文本退化为 item 文本拼接，此时**拼接不再无损**。可结合 §7.4 校验 3 的兜底日志定位。
- **音频分块边界依赖 silero-vad 的检出**（§2.7）：VAD 只在目标切点 ±5s 窗口内找停顿，窗口内没有可用停顿（连续语流、强噪声、纯合成音）时回退能量法；单词恰好被切在块边界时，块边界补空格后仍会得到 `hel lo`——这是分块 ASR 的固有风险，VAD 分块只是把概率降到最低。
- **分块位置与旧镜像不同**（§2.7）：同一音频在当前镜像上的分块切点与旧镜像（能量法）不同，块级 ASR 文本可能在块边界附近有细微差异；对比回归时用 `--audio-chunk-boundary energy` 对齐旧行为。
- **word 粒度未支持**：`timestamp_granularities[]=word` 返回 400。
