# 昇腾 NPU 部署可行性研究（Ascend 910B / Atlas 300I Duo）

> 状态：**研究 + 代码改造已完成（静态验证）；真机验证待执行**（分支 `explore/ascend-npu-deployment`）
> 研究日期：2026-12-05
> 目标硬件：**双目标** —— Ascend 910B（A2，64GB，BF16）与 Atlas 300I Duo（310P，96GB=2×48GB，仅 FP16）
> 部署形态：300I Duo **允许双实例**，每个实例独占一个 die（48GB）
> 实施文档：`docs/ascend-deployment-guide.md`（部署/参数/双实例）、`docs/ascend-offline-deployment.md`（离线交付）

---

## 0. 实施结果（2026-12-05，分支 `explore/ascend-npu-deployment`）

已按本研究的路线 A 完成代码改造，**仅静态验证**（无昇腾实机）：

| 项 | 落地情况 |
|---|---|
| 设备抽象 | 新增 `qwen_asr/service/device.py`（npu/cuda/cpu、显存查询、缓存回收、310P/910B/generic profile）；`scheduler`/`extensions`/`middleware`/`serve`/`demo` 全部接入 |
| 分块/token/dtype | 新增 `--device-profile`、`--asr-chunk-seconds`、`--align-chunk-seconds`、`--max-asr-tokens`、`--aligner-dtype`；310P 默认 120s/4096/512/fp16，910B 默认 180s/8192/4096/bf16 |
| vLLM 0.23 原生模型 | 删除 `qwen_asr/core/vllm_backend`（自定义模型）与 0.14 `build_app/init_app_state` 钩子；改用 vLLM 原生 Qwen3-ASR（registry 已含 `Qwen3ASRForConditionalGeneration`，另有原生 `Qwen3ASRForcedAlignerForTokenClassification`） |
| 扩展注入 | 改用 vLLM 0.23 **公开 `--middleware`**（已静态核对 wheel 源码确认存在）：`serve.py` 写 `QWEN_ASR_EXT_CONFIG` + 追加 `--middleware qwen_asr.service.ascend_app.QwenAsrMiddleware`（**点号分隔**：vLLM 用 `rsplit(".", 1)` 拆模块与属性，`module:Class` 会在真机报 `AttributeError`）；中间件构造期加载扩展、响应 `/health/detail`、请求期懒解析 engine_client |
| 镜像 | 新增 `docker/Dockerfile-qwen3-asr-ascend`（910B/310P 参数化、离线 wheel、构建期自测）；删除 6 个 CUDA Dockerfile |
| 清理 | 删除 CUDA 部署文档 3 份；README/examples/调参/热词文档去 CUDA；`pyproject.toml` 移除 `vllm` extra |
| 静态验证 | `pipeline.self_test()`、`device.self_test()`、9 个设备/profile 单测、serve 参数与 profile 注入/中间件配置静态检查全部通过；Dockerfile 未在昇腾镜像上实际 build |
| 待真机验证 | `torch.npu` 显存/缓存 API、pyannote/CAM++ 算子、双 die 可见性、310P 图模式、RTF、原生模型 `multi_modal_data` 兼容性 |

**静态核对修正**：原研究假设"0.19+ 已迁移到 launchers、0.14 钩子大概率失效"。实际 vLLM 0.23 仍在
`api_server.py` 保留 `build_app(args, supported_tasks, model_config)` 与
`init_app_state(engine_client, state, args, supported_tasks)`，且**已提供公开 `--middleware`**；
因此最终选择公开中间件，彻底移除私有钩子。

---

## 0.1 代码审查结论与处置（2026-12-06，加固轮）

针对"ASR / 强制对齐 / 说话人识别三条链路能否都跑在昇腾卡上"做了代码审查 + 依赖审计，
结论：**三条链路在代码层面均可上卡**，但发现 3 个会导致"跑不起来或永久挂起"的问题与
3 个高概率报错点，本轮已全部修复或参数化，真机验证项见部署手册 §6.1。

### 静态核对到的 vLLM 0.23 原生契约（关键依据）

在容器内下载 `vllm==0.23.0` wheel 核对 `vllm/model_executor/models/qwen3_asr.py`、
`vllm/multimodal/parse.py`、`vllm/inputs/llm.py`、`vllm/transformers_utils/processors/qwen3_asr.py`：

| 事实 | 影响 |
|---|---|
| `Qwen3ASRMultiModalProcessor._get_prompt_updates` 用 `PromptReplacement(target=audio_token)` 把 prompt 中的音频占位符展开为特征长度个 token | **prompt 必须恰好包含每段音频一个 `tokenizer.audio_token`（缺省 `<|audio_pad|>`）**，数量不符直接失败 |
| vLLM 侧 `Qwen3ASRProcessor` 从 tokenizer 读 `audio_token` / `audio_bos_token` / `audio_eos_token` | 占位符应从 tokenizer 取，而非硬编码 |
| `Qwen3ASRMultiModalDataParser._parse_audio_data` 支持 dict（预计算特征）或标准音频项；`np.ndarray` / `torch.Tensor` / `(array, sr)` 直接采信（`np.ndarray` 不重采样） | 现有 `multi_modal_data={"audio": [16k float32 一维数组]}` 合法；需保证 dtype/维度/非空 |
| `TextPrompt` 支持 `multi_modal_data` / `mm_processor_kwargs` | 现有 `engine_client.generate({"prompt":…, "multi_modal_data":…})` 形态可用 |
| `audio_token` 在 HF processor 侧会按特征长度**预展开**（`replace_multimodal_special_tokens`） | vLLM 走 PromptReplacement，故 prompt 里只能放**一个**占位符 |

### 依赖 CUDA 假设审计结论

- 仓库推理链路（`qwen_asr/**`、`examples/**`）**零** `torch.cuda` / `.cuda(` / `"cuda"` 真实调用；
  唯一真实调用在 `finetuning/qwen3_asr_sft.py`（微调脚本，NPU 上退化为 fp32，不属推理链路）；
- `diarize()` 传给 pyannote 的是**内存 waveform 字典**（`{"waveform", "sample_rate"}`），
  不触发 torchcodec/torchaudio 解码分支；
- pyannote 4.0.7 / torchaudio / WeSpeaker 内部是否存在 CUDA 假设与算子限制**只能真机验证**；
- CAM++ 的 Kaldi fbank 已改为固定在 CPU 计算（模型可上 NPU）。

### 处置表

| 编号 | 问题 | 处置 |
|---|---|---|
| P0-1 | 调度器显存查询失败/偏低时**无限等待**（无超时、无降级） | 已修：未知显存连续失败达 `--scheduler-unknown-memory-grace` 次后降级为仅并发限制（只告警一次，查询恢复自动重新纳管）；队列非空时周期重查；排队超 `--scheduler-admission-timeout` 抛错并映射 **503**；`stats()` 增 `degradedDevices` / `memoryQueryState` / `lastBlock` / `queuedOldestAgeSec` |
| P0-2 | serve 阶段早于 vLLM 平台初始化探测设备，可能把昇腾识别成 cpu/generic 并据此注入 vLLM 参数 | 已修：`npu_available()` 先 best-effort `import torch_npu`；新增 `detection_report()`；serve 把 `resolved_profile/resolved_primary` 写入 `QWEN_ASR_EXT_CONFIG`，扩展加载时重新探测并比对告警；昇腾环境特征与探测冲突时启动即告警 |
| P0-3 | ASR prompt 与 vLLM 0.23 原生占位符契约未验证 | 已核对（见上表）并实现 `--asr-prompt-mode {auto,repo,vllm}`：提交前校验占位符数量、失败回退备用 prompt 重试一次、统一转可读错误；音频负载规范化为 16k 单声道 float32 |
| P1-4 | 对齐器 `device_map="npu:0"` 依赖 accelerate，失败回退会**丢 dtype** | 已修：回退路径保留 `dtype` 与 `attn_implementation`；加载后打印实测 device/dtype |
| P1-5 | 未显式指定 `attn_implementation`（config 若预置 FA2 会在 NPU 失败）；CPU 上仍可能用 bf16 | 已修：`--aligner-attn {auto,sdpa,eager}`（默认 sdpa）；cpu 设备强制 float32 |
| P1-6 | 说话人搬移失败信息不可操作；CAM++ docstring 示例 `to("auto")` 会直接抛错；fbank 跑在设备上 | 已修：搬移失败抛中文 RuntimeError（含 `--diarizer-device cpu` 建议）；`to()` 校验设备串；新增 `feature_device`（默认 CPU） |
| P2 | 显存预估常量为 GPU 经验值；适配器缺实例化冒烟 | 已参数化（`--align-mem-base-mb` / `--align-mem-per-batch-mb` / `--diar-mem-base-mb` / `--diar-mem-per-sec-mb`）；新增 4 个单测文件（调度准入 / 对齐器加载 / ASR prompt / 中间件适配器），静态验证 49 项全绿 |

---

## 0.2 构建期实测发现（310P 基座 `v0.23.0.post1-310p`）

在无 NPU 驱动的构建容器里实际构建时，暴露了 4 个与可行性假设不同的事实，均已在
Dockerfile / 仓库代码中处理：

| # | 实测事实 | 影响 | 处置 |
|---|---|---|---|
| 1 | 基座 Python 3.12.13、torch `2.10.0+cpu` + torch_npu `2.10.0.post4`，**transformers 5.5.4**，且 vllm-ascend 0.23.0.post1 **硬钉 `transformers==5.5.4`** | 原 Dockerfile 把 transformers 钉到 4.57.6 会破坏 vLLM Ascend；本仓 transformers 后端按 4.x API 编写 | Dockerfile 不再安装/降级 transformers；`modeling_qwen3_asr.py` 增加 `check_model_inputs` 4.x/5.x 兼容封装，`configuration_qwen3_asr.py` 的 `get_text_config` 增加 5.x 初始化期防御；补 `cache_position` 文档消除 5.x `auto_docstring` 报错 |
| 2 | pyannote.audio 4.0.7 的依赖链（pyannote-core 6.x）要求 `numpy>=2.0`，基座是 1.26.4；vllm / vllm-ascend / torch_npu 对 numpy 无版本约束，但基座 `mistral-common 1.11.7` 要求 `numpy<2.4`、`numba 0.67` 要求 `<2.6` | 约束 numpy 到 1.26.4 会 `ResolutionImpossible`；完全放开则 pip 装 2.5.x 并与 mistral-common 冲突 | 新增 `docker/ascend_constraints.py`：快照基座 → pip constraints → 安装后复核，锁死 torch 家族与 transformers/tokenizers，**numpy 划区间 `>=2.0,<2.4`**（实测装到 2.3.5，torch 栈与 vLLM 不受影响） |
| 3 | 不加护栏时，pyannote 依赖链会把 **torch 升到 2.15.0、numpy 升到 2.5.5、拉入 triton 3.9.0** | torch_npu / vLLM Ascend 被破坏，torchcodec 报 `libtorchcodec_core4.so: undefined symbol` | 护栏拦截（构建期 `[guard] OK 基座关键依赖未被改动`） |
| 4 | 基座 `site-packages/triton` 只有空目录（无任何 `.py`），形成空命名空间包 | `torch._dynamo` 导入时 `triton.language.dtype` 报 AttributeError → `transformers` / vLLM **全部无法导入** | 构建期在"目录内无 `.py`"时删除该目录（真实 triton 安装不会被误删）；构建期用 `docker/npu_stub`（torch_npu 桩）验证后端可导入 |

| 5 | 基座是多架构镜像（amd64 + arm64），但构建产物只含构建机架构；x86 镜像在 Kunpeng/arm64 主机上 `exec format error`；且 **torchcodec 0.10 无 aarch64 wheel**（0.11+ 面向 torch 2.11），而 pyannote 4.x 硬声明 `torchcodec>=0.7` | 直接拷 x86 镜像到 ARM 主机无法启动；ARM 上照原 Dockerfile 装 torchcodec 会失败 | Dockerfile 依赖安装按 `uname -m` 分支：aarch64 跳过 torchcodec，pyannote 改 `--no-deps` + 显式依赖（pyannote 的 `core/io.py` 对 torchcodec 是 try/except 降级，服务侧只传内存 waveform）；文档给出 arm64 基座/交叉构建与离线 wheelhouse 配方 |
| 6 | 910B 基座 `v0.23.0.post1` 也是多架构，实测 arm64 变体为 **torch 2.10.0+cpu / transformers 5.5.4 / vllm 0.23.0 / vllm_ascend 0.23.0.post1 / numpy 1.26.4**，与 310P 基座同构 | 同一 Dockerfile 可同时服务两代硬件（`TARGET=910b`），torchcodec 版本无需改（默认 `0.10.*`） | 已交叉构建 `qwen3-asr-offline:ascend-910b-arm64` 并导出 tar；部署手册新增 §3.2 产物导出/加载，离线手册 §4.1b 泛化为 310P/910B 通用 |
| 7 | 310P 对齐器 `masked_scatter` 触发 `IndexPutV2` AICPU fault（CANN 以 E39999 异步上报，请求仍 200，但对齐结果不可信）；pyannote segmentation 在 310P NPU 上直接 `ACL 507018`（请求 500） | 对齐需要绕开掩码写回；说话人识别不能整条管线放 310P NPU | 对齐器 310P 改 CPU 合并（一次性 INFO + 失败回退设备路径 + dtype/device 一致性）；diarizer 310P 默认 CPU，新增 `--diarizer-npu-ops pyanet-fp16` 只搬 segmentation 并给 LSTM 打 FP16 包装，失败自动回退 CPU 重试（310P 未验证，默认 off） |
| 8 | 进一步排查发现 **vLLM 0.23 自身的 Qwen3-ASR** 也用布尔掩码写回合并音频特征（`vllm/model_executor/models/utils.py:491` 的 `inputs_embeds[is_multimodal] = ...`），该路径在 engine 进程内 | 即使对齐器/说话人已改 CPU，engine 侧仍可能打印 `IndexPutV2` / `E39999` 异步告警 | 请求 200 且转写/时间戳正确时按"异步告警"处理；本仓补丁只覆盖对齐器与 diarizer，engine 侧需等 vllm-ascend 修复或路由开关 |
| 9 | 310P 与 910B 的 **NPU LSTM dtype 要求相反**：310P 实测要求 FP32（FP16 输入报 `ValueError: input must have the type torch.float32`），910B 社区方案要求 FP16 | 现有 `pyanet-fp16` 在 310P 必失败并回退 CPU；不能照搬 910B 经验 | 新增 `--diarizer-npu-ops pyanet-fp32`（只搬 segmentation、保持 FP32、不装 LSTM 包装、失败自动回退）；310P 默认仍 `off`，`pyanet-fp32` 标注实验性，需真机验证算子覆盖与精度 |

构建结果（310P，无驱动）：`[guard] OK 基座关键依赖未被改动`、`[deps] 移除空的 triton 命名空间目录`、
`[verify] torch 2.10.0+cpu | torchcodec 0.10.0`、`[verify] backend import ok on transformers 5.5.4`、
`[verify] vllm 0.23.0`、`[verify] OK`。**运行期（带 NPU 驱动）仍未验证**：transformers 5.5.4 下
对齐器/processor 的实际前向、numpy 2.x 与基座 numba/scipy 的兼容性、pyannote 上卡等，见部署手册 §6.1。

---

## 1. 结论摘要

**总体可行**，但**不能直接复用现有 CUDA 镜像与依赖栈**，需要一层设备抽象和一个新的昇腾镜像。

推荐路线（路线 A，原生模型）：

- vLLM **0.23.0** + vLLM Ascend **0.23.0(.post1)**：Qwen3-ASR 自 vLLM 0.19 起为上游原生模型，且 0.23 仍在 `transformers 4.x` 兼容窗口内；
- 删除/门控本仓库 `qwen_asr/core/vllm_backend` 的自定义 vLLM 模型（Ascend 侧用原生实现），仅保留 transformers 后端的对齐器；
- 扩展层（对齐 + 说话人 + segment 接口）从 vLLM 0.14 私有 `build_app/init_app_state` 钩子迁到公开扩展点或独立外壳；
- 同一套代码按“厂商 profile”输出两套启动参数与两个镜像 tag。

不推荐路线（路线 B，保持 vLLM 0.14）：虽然 `vllm-ascend v0.14.0rc1` 有预构建镜像，但 Qwen3-ASR 在该版本上只能走本仓库自定义模型，310P/910B 均无官方验证，RC 质量且 CANN 8.5.0 偏旧，仅建议作为 1~2 天 PoC。

**版本窗口是本项目的硬约束**：

| vLLM | transformers 约束 | 与本项目 `transformers==4.57.6` | 可用性 |
|---|---|---|---|
| 0.19.1 | `>=4.56.0`（排除 5.0~5.5.0） | 兼容 | Qwen3-ASR 原生起点 |
| 0.23.0 | `>=4.56.0`（排除 5.0~5.5.0） | **兼容** | **推荐目标（final）** |
| 0.24.0 | `>=5.5.3` | 不兼容 | 需重写本项目 transformers 后端 |
| 0.26.0 | `>=5.5.3` | 不兼容 | — |
| 0.30.0 | `>=5.10.4` | 不兼容 | — |

因此“官方最新稳定栈 vLLM 0.30 + CANN 9.2.1”对本项目**不可行**，除非接受 `core/transformers_backend`（processor/modeling，按 4.57 编写）的整体升级。

---

## 2. 版本与镜像矩阵

| 组件 | 910B（A2） | 300I Duo（310P） | 说明 |
|---|---|---|---|
| 镜像 | `quay.io/ascend/vllm-ascend:v0.23.0.post1` | `quay.io/ascend/vllm-ascend:v0.23.0.post1-310p` | 310P 的 `-310p` tag 已确认存在（2026-09-22 更新） |
| vLLM | 0.23.0 | 0.23.0 | 原生 Qwen3-ASR |
| vLLM Ascend | 0.23.0.post1 | 0.23.0.post1 | 与上游 vLLM 版本号对齐 |
| CANN | 9.1.0（随镜像） | 9.1.0（随镜像） | 以镜像内版本为准 |
| torch / torch_npu | 2.10.0 / 2.10.0.post4（表列） | 同左 | 上游 vLLM 0.23 PyPI 元数据写 `torch==2.11.0`，与 Ascend 表不一致——**以镜像内 `pip show` 为准** |
| dtype | BF16 | **FP16（不支持 BF16）** | 310P 强制 `--dtype float16` |
| 单实例显存 | 64GB | **48GB/die**（整卡 96GB = 2×48GB 物理隔离） | 双实例各绑一个 die |
| 对齐器 dtype | bfloat16 | **float16** | 需按厂商自动选择，不能只靠 try/except |
| Triton | triton-ascend 3.2.0 | **不支持 triton-ascend** | 用官方镜像无需处理；源码安装需卸载 triton |
| 官方 Qwen3-ASR 验证 | 教程给出 A2 启动命令 | 310P 单卡已验证（vLLM Ascend 0.23.0） | 主模型有依据；对齐/说话人扩展仍需自测 |

> 参考：vLLM Ascend 官方 Qwen3-ASR-1.7B 教程（A2 镜像示例为 v0.22.1rc1，310P 验证使用 0.23.0）、vLLM Ascend Versioning Policy、PyPI vLLM 0.19.1/0.23.0/0.24.0/0.26.0/0.30.0 元数据。

**依赖调整**（以 0.23 镜像内实际版本为准）：

- `transformers==4.57.6` 保持；
- `torchcodec` 改与镜像 torch 配对：torch 2.10 → `0.10.*`，torch 2.11 → `0.11.*`（当前 0.9.x 只配 torch 2.9）；
- `pyannote.audio==4.0.7`、`silero-vad==6.2.3` 保持（需实测 NPU 算子覆盖）；
- 不要安装 `vllm==0.14.0`、CUDA 版 `flash-attn`、`nvidia-*` 依赖；
- 310P 若走源码构建，先 `pip uninstall -y triton triton-ascend`。

---

## 3. 现状审计：CUDA / NVIDIA 耦合点

| 文件 | 现状 | 影响 |
|---|---|---|
| `qwen_asr/service/scheduler.py` | `normalize_device` 只识别 `cuda:`/`cpu`；`_query_mem_info` 调 `torch.cuda.mem_get_info`；类名/日志/字段均为 GPU/Vram | NPU 设备会被当成 CPU，**不参与显存准入**，双并发时有 OOM 风险；`/health/detail` 显存字段为 null |
| `qwen_asr/service/extensions.py` | `VLLM_PRIMARY_DEVICE = "cuda:0"`；`should_inject_gmu` 按 cuda:0 判定 | NPU 上不会自动注入 `--gpu-memory-utilization 0.70`，vLLM 默认吃满显存，扩展模型无空间 |
| `qwen_asr/cli/serve.py` | `--aligner-device` / `--diarizer-device` 默认 `cuda:0`；日志文案 GPU 化 | NPU 上需显式传 `npu:0`，否则启动即失败 |
| `qwen_asr/service/middleware.py` | `_release_gpu_cache` 用 `torch.cuda.is_available()` + `torch.cuda.empty_cache()` | NPU 上不回收缓存，可能复现"首任务后永久排队" |
| `qwen_asr/core/vllm_backend/qwen3_asr.py` | 依赖 vLLM 0.14 内部模块（`qwen3_omni_moe_thinker`、`mm_encoder_attention` 等）；按 `AttentionBackendEnum.FLASH_ATTN` 判断 | 0.23 下不再需要（原生模型）；继续注册会覆盖原生实现 |
| `qwen_asr/cli/serve.py` | 钩住 `vllm.entrypoints.openai.api_server.build_app` + `init_app_state`（0.14 私有布局） | 0.19+ 已向 `entrypoints.launchers ... build_and_serve` 重构，钩子大概率失效 |
| `docker/Dockerfile-qwen3-asr-cu128` | `nvidia/cuda` 基座、CUDA 版 flash-attn、`vllm==0.14.0` | 不能用于昇腾 |
| `qwen_asr/inference/utils.py` | `MAX_ASR_INPUT_SECONDS=1200`、`MAX_FORCE_ALIGN_INPUT_SECONDS=180` | 310P 的 4096 上下文放不下（180s≈4500 token、1200s≈3 万 token） |
| `qwen_asr/service/middleware.py` | `SamplingParams(max_tokens=4096)` 写死 | 310P `max_model_len=4096` 下 prompt+输出超限 |
| `qwen_asr/inference/campplus_speaker_embedding.py` | fbank 在 CPU、embedding 网络可 `.to(device)` | NPU 算子覆盖未知，可先 CPU |
| `qwen_asr/cli/demo.py` | 示例默认 `cuda:0` / `flash_attention_2` | 仅演示，不影响服务 |

---

## 4. 改造方案

### 4.1 P0：设备抽象层（两目标共用）

新增 `qwen_asr/service/device.py`（或并入 scheduler）：

- `detect_vendor()`：`torch.npu.is_available()` → `"npu"`，`torch.cuda.is_available()` → `"cuda"`，否则 `"cpu"`；
- `primary_device()`：NPU → `npu:0`，CUDA → `cuda:0`（替换 `VLLM_PRIMARY_DEVICE` 常量语义）；
- `normalize_device`：支持 `npu`/`npu:N`/`auto`；
- `device_index`：识别 `npu:N`；
- `mem_get_info`：CUDA 用 `torch.cuda.mem_get_info`，NPU 用 `torch.npu.mem_get_info`，失败返回 `None`（沿用"查询失败即保守等待"）；
- `empty_cache`：按厂商分派；
- `default_dtype(device)`：310P → `float16`，910B → `bfloat16`，CPU → `float32`。

调用点改造：

- `scheduler.py`：设备解析、显存查询、启动校验、`stats()` 文案（API 字段 `freeVramMb/totalVramMb` 保持不变，新增 `deviceType` 可选）；
- `extensions.py`：主设备判定、gmu 自动注入、`_load_aligner` 的 dtype、`_device_roles`；
- `serve.py`：两个设备参数默认 `auto`；`AUTO_GPU_MEMORY_UTILIZATION` 逻辑保留（`--gpu-memory-utilization` 在 vllm-ascend 下名称不变）；
- `middleware.py`：`empty_cache` 分派。

### 4.2 P0：分块与上下文预算（310P 必改）

新增启动参数（同时服务 segment 模式与标准模式）：

| 参数 | 910B 默认 | 310P 默认 | 说明 |
|---|---|---|---|
| `--asr-chunk-seconds` | 180 | **120** | 单块 ASR 输入上限（约 3000 token @120s） |
| `--align-chunk-seconds` | 180 | **120** | 对齐块上限（对齐器本身支持 180s） |
| `--max-asr-tokens` | 4096 | **512** | `SamplingParams.max_tokens`；ASR 输出远小于此 |
| `--max-model-len`（vLLM 透传） | 8192 | **4096** | 310P 上下文按平方吃显存，不轻易调大 |
| `--max-num-batched-tokens` | 8192 | **4096** | 覆盖单块 prefill |

标准转写模式（非 segment）当前按 1200s 分块，310P 上不可用，必须同步降到 `--asr-chunk-seconds`；或在 310P profile 下显式禁用标准模式（返回 400/503 并说明）。

### 4.3 P1：原生模型与扩展层解耦

- **模型注册**：Ascend + vLLM ≥0.19 时**不注册** `qwen3_asr.core.vllm_backend.Qwen3ASRForConditionalGeneration`，改用原生 `Qwen3-ASR`（`model_type=qwen3_asr`）；用环境变量（如 `QWEN_ASR_VLLM_BACKEND=native|custom`）或版本判断门控，CUDA 0.14 路径保持 custom。
- **扩展注入**：替换 `build_app/init_app_state` monkey-patch。优先验证 vLLM 0.23 是否提供 `--middleware`（ASGI 中间件）公开入口：
  - `TranscriptionsMiddleware` 改为通过 `--middleware` 挂载；
  - `engine_client` 继续用 `scope["app"].state.engine_client` 请求期懒解析；
  - `/health/detail` 由中间件自身处理（或单独的公开插件入口）；
  - 若 `--middleware` 不可用，退化为"独立 FastAPI 外壳包住 vLLM app"，仍比私有钩子稳定。
- **生成调用**：`engine_generate` 的 `{"prompt": ..., "multi_modal_data": {"audio": [wav]}}` 需按 0.23 原生 processor 约定核对（audio 形态、prompt 占位符、`--max-model-len` 下的 `max_tokens` 上限）。
- 去掉 `--api-server-count > 1` 的硬拒绝（若中间件方案不再依赖单进程 monkey-patch）。

### 4.4 P1：镜像

新增 `docker/Dockerfile-qwen3-asr-ascend`（不覆盖 CUDA 镜像），支持 `--build-arg BASE_IMAGE=...` 与 `--build-arg TARGET=910b|310p`：

- 基座：`v0.23.0.post1` / `v0.23.0.post1-310p`；
- `apt install ffmpeg libsndfile1`（torchcodec/pyannote 依赖）；
- 安装本项目时**排除** `vllm`/`torch`/CUDA 依赖（`--no-deps` 或拆分 extras），避免把 0.14 CUDA 栈拉回来；
- 安装 `pyannote.audio==4.0.7`、`silero-vad==6.2.3`、与镜像 torch 配对的 `torchcodec`、`transformers==4.57.6`；
- 构建期校验：`torch.npu.is_available()`、`import vllm, vllm_ascend`、`import torchcodec`、`silero_vad.load_silero_vad()`、`pipeline.self_test()`；
- 离线部署：pyannote/silero/torchcodec/transformers 的 wheel 需进离线 wheel 目录（沿用 `docker/wheels/` 的机制）。

### 4.5 P1：双实例部署（300I Duo）

96GB 是 2×48GB 物理隔离，单进程只能用一个 die。允许双实例时：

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
  -v /data/models:/models:ro -p 8001:80 \
  qwen3-asr-offline:ascend-310p ...

# 实例 B：die 1（设备节点换成 davinci1，ASCEND_VISIBLE_DEVICES=1，端口 8002）
```

- 每实例 48GB，各自加载一份模型（fp16 约 3.4GB 权重 + KV）；
- 前置 nginx 做上游负载均衡（`/health` 探活，长音频超时 ≥900s，`client_max_body_size` 与现有部署一致）；
- 每实例 `--max-concurrent-tasks` 建议 1~2，总量按压测确定；
- 两实例共享只读模型目录，不需要共享缓存；
- 910B 若有多卡，同样可按 `ASCEND_VISIBLE_DEVICES` 一卡一实例。

### 4.6 P2：扩展模型设备策略

- 第一版：`--aligner-device cpu`、`--diarizer-device cpu`，先把服务链路跑通；
- 第二版：310P 上尝试 `npu:1`（另一个 die）或与 vLLM 共卡（gmu 降到 0.6~0.7），910B 上尝试 `npu:0`；
- CAM++ 的 fbank 保持 CPU，只搬 embedding 网络；pyannote 的 LSTM/conv 若算子不支持会自动回退或报错，需逐模块验证。

---

## 5. 启动参数 profile

| 参数 | 910B（A2） | 300I Duo（310P） |
|---|---|---|
| `--dtype` | 不传（BF16 默认） | **`float16`** |
| `--max-model-len` | `8192` | `4096` |
| `--max-num-batched-tokens` | `8192` | `4096` |
| `--gpu-memory-utilization` | `0.70` | `0.70` |
| `--tensor-parallel-size` | `1` | `1` |
| `--enforce-eager` | 建议先开（稳定优先） | 不用；改用官方图模式配置 |
| 额外图模式参数 | — | `--additional-config '{"ascend_compilation_config":{"fuse_norm_quant":false,"enable_npu_graph_ex":false}}'` + `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,4]}'` |
| `--asr-chunk-seconds` | `180` | `120` |
| `--align-chunk-seconds` | `180` | `120` |
| `--max-asr-tokens` | `4096` | `512` |
| `--shm-size` | `1g` | `10g` |
| 设备挂载 | `/dev/davinci*` 等（同 A2 表） | 同左，双实例各一个 die |

> 310P 的图模式配置来自官方 Qwen3-ASR 教程；先按原样跑通，再评估是否需要 `--enforce-eager` 兜底。

---

## 6. 风险与验证

| 风险 | 等级 | 验证方式 | 兜底 |
|---|---|---|---|
| vLLM 0.23 的扩展钩子不可用（`build_app` 已重构） | 中高 | 镜像内检查 `--middleware` 与 `api_server` 符号 | 独立 FastAPI 外壳 / `AsyncLLMEngine` 自建服务 |
| 310P 上下文不足导致长音频失败 | 中 | 120s 块 + `max_model_len 4096` 跑 1h 音频 | 再降块长到 90s；或禁用标准模式 |
| `max_tokens` 与 `max_model_len` 冲突 | 中 | 发 120s 请求观察是否报 "max_tokens too large" | `--max-asr-tokens 512` 或动态裁剪 |
| 对齐器 bf16 在 310P 静默异常 | 中 | fp16 与 CPU 结果对比时间戳 | 强制 `--aligner-dtype float16` |
| pyannote/CAM++ 在 310P 算子不支持 | 中 | 同音频 CPU vs NPU 结果/耗时对比 | 固定 CPU |
| 双实例显存/端口/模型加载冲突 | 低 | 两 die 同时起服务，压双并发 | 单实例降级 |
| 长音频吞吐不达标（310P 204.8GB/s/die） | 中 | 1h 音频 RTF、双并发 RTF | 降块长/降并发/双实例 |
| vLLM 0.23 已知 CVE（0.24+ 修复） | 低（内网离线） | 威胁建模：是否对外暴露 | 若需公网，评估升级 0.24+ 并接受 transformers 5.x 改造 |
| 镜像 torch 实际版本与表不一致（2.10 vs 2.11） | 中 | `pip show torch torchcodec transformers` | 按实际版本重配 torchcodec |

---

## 7. PoC 里程碑与验收

| 里程碑 | 内容 | 预估 | 验收标准 |
|---|---|---|---|
| M0 | 目标机分别用 910B / 310P 镜像直跑原生 Qwen3-ASR（不接本项目） | 1 天 | 120s/180s 音频可转写；记录显存、RTF、`max_model_len` 上限 |
| M1 | 设备抽象层 + Ascend Dockerfile（扩展模型先 CPU） | 3~5 天 | `qwen-asr-serve` 在两种卡上启动；`/health/detail` 正常；segment 接口 200 |
| M2 | 分块/token/dtype 参数化 + 310P 120s profile | 3~5 天 | 1h 音频端到端成功；拼接无损；无 OOM；310P 单实例稳定 |
| M3 | 双实例 + 负载均衡；扩展模型上 NPU 评估 | 3~5 天 | 双并发全部 200；两 die 利用率合理；RTF 达标 |
| M4 | 文档与镜像固化（离线 wheel、构建校验、回滚） | 2~3 天 | 内网可重复构建；回滚到 CUDA 镜像不受影响 |

总计约 **2~3 周**（不含硬件排队与联调等待）。

---

## 8. 未决问题

1. 两个镜像内 torch 实际是 2.10 还是 2.11（决定 torchcodec 0.10/0.11），需在目标机 `pip show` 确认。
2. vLLM 0.23 是否提供 `--middleware` 公开入口；若没有，采用哪种外壳方案。
3. 910B 的卡数：单卡单实例，还是多卡多实例。
4. 业务可接受的长音频 RTF 上限（例如 1h 音频 ≤ 10 分钟）。
5. 是否要求 CUDA 版与 Ascend 版**同代码库同分支**长期共存（决定设备抽象层的抽象程度与 CI 矩阵）。

---

## 9. 参考

- vLLM Ascend 安装指南与 Versioning Policy（2026-12-03 文档）：镜像 tag、CANN/torch_npu 配对、设备挂载。
- vLLM Ascend 官方教程《Qwen3-ASR-1.7B》：310P 启动命令、`--dtype float16`、图模式配置、`max_model_len` 告警。
- vLLM Ascend Recipes：Qwen3-ASR-1.7B 在 Atlas 300I DUO（310P）单卡、vLLM Ascend 0.23.0 的验证记录。
- PyPI vLLM 0.19.1 / 0.23.0 / 0.24.0 / 0.26.0 / 0.30.0 元数据：torch/transformers/torchcodec 约束。
- Quay.io `ascend/vllm-ascend` tag API：`v0.23.0-310p` / `v0.23.0.post1-310p` 等镜像存在性。
