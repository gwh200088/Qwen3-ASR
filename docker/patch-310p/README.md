# patch-310p：310P 快速验证补丁（对齐合并加固 + 说话人上卡开关）

> **已过期（2026-12-09）**：本目录是过渡补丁包。当前整包镜像
> `qwen3-asr-offline:ascend-310p-arm64` 已包含下列全部修复，**请直接使用整包镜像**，
> 本目录仅保留作历史参考（其中的 4 个源码副本会与仓库源码漂移，不要再基于它构建）。

一次性过渡包：基于服务器上**已经加载**的 `qwen3-asr-offline:ascend-310p` 镜像，
只替换 4 个修复文件，几十秒即可完成构建，用于内网快速验证。

## 1. 包含的修复

| # | 文件 | 内容 |
|---|---|---|
| 1 | `qwen_asr/core/transformers_backend/modeling_qwen3_asr.py` | 对齐器音频特征合并在 310P 上改到 CPU 执行（规避 `masked_scatter` → `IndexPutV2` 的 AICPU fault）；首次触发打印一次 INFO；CPU 合并失败回退设备路径，设备路径失败报错并提示 `QWEN_ASR_ALIGNER_MERGE_ON_CPU=1` |
| 2 | `qwen_asr/service/extensions.py` | 310P 且未显式指定 `--diarizer-device` 时 diarizer 默认 `cpu` 并 WARNING；新增 `--diarizer-npu-ops` 解析与 `ExtensionState.diarizer_npu_ops(_state)` |
| 3 | `qwen_asr/cli/serve.py` | 新增 `--diarizer-npu-ops {off,pyanet-fp16}`（默认 off） |
| 4 | `qwen_asr/inference/qwen3_speaker_diarizer.py` | 开启后只把 segmentation 搬到 NPU，并给其内部 `nn.LSTM` 安装 FP16 输入包装；embedding（含 CAM++）与 PLU/VBx 聚类留 CPU；搬移/前向失败自动回退 CPU 并重试一次 |

默认 `off`：310P/910B 行为与现有镜像一致（310P 的 diarizer 仍默认 CPU）。

## 2. 包内容

```text
patch-310p/
├── Dockerfile
├── README.md
└── qwen_asr/
    ├── cli/serve.py
    ├── service/extensions.py
    ├── inference/qwen3_speaker_diarizer.py
    └── core/transformers_backend/modeling_qwen3_asr.py
```

镜像内目标路径由 Dockerfile 通过 `find_spec("qwen_asr")` 动态定位，不写死 Python 版本。

## 3. 构建

```bash
cd /root
unzip -o patch-310p.zip -d patch-310p
cd patch-310p

# 默认 BASE_IMAGE=qwen3-asr-offline:ascend-310p
docker build -f Dockerfile -t qwen3-asr-offline:ascend-310p-fix .
```

tag 不同时显式覆盖：

```bash
docker build -f Dockerfile \
  --build-arg BASE_IMAGE=qwen3-asr-offline:ascend-310p-arm64 \
  -t qwen3-asr-offline:ascend-310p-fix .
```

成功日志：

```text
[patch] qwen_asr at /usr/local/python3.12.13/lib/python3.12/site-packages/qwen_asr
[patch] serve: --diarizer-npu-ops
[patch] extensions: resolve_extension_devices
[patch] diarizer: segmentation npu ops
[patch] modeling: merge audio features
[patch] OK
```

> 若出现 `failed to fetch oauth token ... auth.docker.io`：说明 Dockerfile 被加回了
> `# syntax=...`，删掉该行。

## 4. 镜像内校验（启动前）

```bash
IMG=qwen3-asr-offline:ascend-310p-fix
PKG=/usr/local/python3.12.13/lib/python3.12/site-packages/qwen_asr

docker run --rm --entrypoint grep $IMG -n "diarizer-npu-ops" "$PKG/cli/serve.py"
docker run --rm --entrypoint grep $IMG -n "_enable_segmentation_npu" "$PKG/inference/qwen3_speaker_diarizer.py"
docker run --rm --entrypoint grep $IMG -n "_merge_audio_features" "$PKG/core/transformers_backend/modeling_qwen3_asr.py"
```

三条都应各命中一次；`python3 -m compileall` 已在构建期执行。

## 5. 替换镜像并重建容器

```bash
docker tag qwen3-asr-offline:ascend-310p-fix qwen3-asr-offline:ascend-310p
docker update --restart=no qwen3-asr
docker rm -f qwen3-asr
sh /root/start_sh/start_qwen3_asr.sh
```

> 必须 `rm` 重建容器；仅 `docker restart` 不会切换到新镜像。

## 6. 启动验证

```bash
docker logs -f qwen3-asr | grep -E "QwenAsrMiddleware|设备档位|说话人识别|音频特征合并|Traceback|507018"
```

期望：

- 默认（不传 `--diarizer-npu-ops`）：
  ```text
  设备档位 310p 且未显式指定 --diarizer-device：... 已自动改用 cpu
  ```
- 发 segment 请求时，首次出现且仅一次：
  ```text
  音频特征合并在 CPU 执行（规避 310P 的 IndexPut AICPU fault）: device=npu:0
  ```
  请求返回 200，且不应再出现 `IndexPutV2 ... aicpu exception`。

## 7. 尝试说话人 segmentation 上卡

```bash
--diarizer-npu-ops pyanet-fp16 \
--diarizer-device npu:0
```

期望日志：

```text
说话人识别：segmentation 已搬至 npu:0（pyanet-fp16，包装 N 个 LSTM）；embedding/聚类保持 cpu
```

若 310P 不支持 LSTM FP16，会自动回退：

```text
说话人识别 segmentation 在 NPU 上执行失败（RuntimeError: ACL stream synchronize failed ...），已回退 cpu；...
```

请求仍返回 200（CPU 结果）。`/health/detail` 的 `diarizerNpuOpsState` 可看到 `active` / `fallback`。

## 8. 常见问题

| 现象 | 原因 | 处理 |
|---|---|---|
| 构建报 `auth.docker.io` 超时 | Dockerfile 中出现了 `# syntax=` | 删除该行 |
| 找不到基础镜像 | 服务器 tag 与默认值不同 | `--build-arg BASE_IMAGE=<实际 tag>` |
| 启动仍报 `ACL stream synchronize failed` | 未 `rm` 旧容器 / 未传 `--diarizer-device cpu` | `docker rm -f` 重建；或显式 `--diarizer-device cpu` |
| 开启上卡后每次请求都回退 | 310P 不支持 LSTM FP16（预期风险） | 保持 `--diarizer-npu-ops off`，等待后续适配 |
| `container name already in use` | 旧容器未删除 | `docker rm -f qwen3-asr` |

## 9. 备注

- 本目录是**一次性过渡包**；整包镜像重建后应删除，避免与仓库源码漂移。
- 仓库端对应提交：`explore/ascend-310p` 分支（对齐合并加固 + `--diarizer-npu-ops`）。
- 310P 上 LSTM FP16 是否受支持尚未验证；失败会自动回退 CPU，不影响服务可用性。
