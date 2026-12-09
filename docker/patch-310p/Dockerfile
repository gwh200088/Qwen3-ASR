# 310P 快速验证补丁镜像：基于服务器上已加载的镜像，只替换 4 个修复文件。
#
# 包含的修复
# ----------
# 1. 对齐器音频特征合并加固（modeling_qwen3_asr.py）
#    310P 上 masked_scatter 会落到 AICPU 的 IndexPutV2 并报 aicpu exception
#    （CANN 以 E39999 异步上报，请求仍 200 但对齐结果不可信）。改为 310P 下在
#    CPU 合并后搬回，首次触发打印一次 INFO；CPU 合并失败回退设备路径，设备
#    路径失败时报错并提示 QWEN_ASR_ALIGNER_MERGE_ON_CPU=1。
# 2. 310P diarizer 默认 CPU（extensions.py）
#    未显式指定 --diarizer-device 时自动落到 cpu（pyannote LSTM 在 310P NPU
#    上会报 ACL 507018），并打 WARNING 说明原因。
# 3. 新增 --diarizer-npu-ops {off,pyanet-fp16}（serve.py / extensions.py /
#    qwen3_speaker_diarizer.py）
#    开启后只把 segmentation 搬到 NPU，并给其内部 nn.LSTM 安装 FP16 输入包装；
#    embedding（含 CAM++）与 PLU/VBx 聚类留 CPU；搬移或前向失败自动回退 CPU
#    并重试一次（状态记录为 fallback，只告警一次）。默认 off，不影响 910B。
#
# 用法（在服务器上，与本 Dockerfile 同级目录）：
#   docker build -f Dockerfile -t qwen3-asr-offline:ascend-310p-fix .
#   docker tag qwen3-asr-offline:ascend-310p-fix qwen3-asr-offline:ascend-310p
#   docker update --restart=no qwen3-asr && docker rm -f qwen3-asr
#   sh /root/start_sh/start_qwen3_asr.sh
#
# 注意：这里**不要**写 `# syntax=docker/dockerfile:1`——BuildKit 会去 Docker Hub
# 拉取 syntax 镜像，内网/离线环境会直接失败。

ARG BASE_IMAGE=qwen3-asr-offline:ascend-310p
FROM ${BASE_IMAGE}

COPY qwen_asr/cli/serve.py /tmp/patch/serve.py
COPY qwen_asr/service/extensions.py /tmp/patch/extensions.py
COPY qwen_asr/inference/qwen3_speaker_diarizer.py /tmp/patch/diarizer.py
COPY qwen_asr/core/transformers_backend/modeling_qwen3_asr.py /tmp/patch/modeling.py

RUN set -e; \
    PKG="$(python3 -c "import importlib.util as u; print(u.find_spec('qwen_asr').submodule_search_locations[0])")"; \
    echo "[patch] qwen_asr at ${PKG}"; \
    cp /tmp/patch/serve.py "${PKG}/cli/serve.py"; \
    cp /tmp/patch/extensions.py "${PKG}/service/extensions.py"; \
    cp /tmp/patch/diarizer.py "${PKG}/inference/qwen3_speaker_diarizer.py"; \
    cp /tmp/patch/modeling.py "${PKG}/core/transformers_backend/modeling_qwen3_asr.py"; \
    grep -q 'diarizer-npu-ops' "${PKG}/cli/serve.py" && echo "[patch] serve: --diarizer-npu-ops"; \
    grep -q 'resolve_extension_devices' "${PKG}/service/extensions.py" && echo "[patch] extensions: resolve_extension_devices"; \
    grep -q '_enable_segmentation_npu' "${PKG}/inference/qwen3_speaker_diarizer.py" && echo "[patch] diarizer: segmentation npu ops"; \
    grep -q '_merge_audio_features' "${PKG}/core/transformers_backend/modeling_qwen3_asr.py" && echo "[patch] modeling: merge audio features"; \
    python3 -m compileall -q "$PKG"; \
    rm -rf /tmp/patch; \
    echo "[patch] OK"

# 说明：不做 import 冒烟——构建容器没有 CANN 驱动，import torch/qwen_asr 会触发
# torch_npu 加载失败；上面用文本校验 + compileall 校验语法与关键实现。
LABEL org.qwen-asr.patch="310p-align-merge+diarizer-npu-ops"
