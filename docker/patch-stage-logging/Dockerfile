# 阶段日志 + 多设备缓存 + 310P 对齐 CPU 合并 + 说话人 pyanet-fp32（内网验证包）。
#
# 包含
# ----
# 1. 每阶段设备/耗时日志（middleware.py）+ 包级日志 handler（ascend_app.py）
# 2. 多设备 empty_cache（device.py/middleware.py）
# 3. 310P 告警与实时状态（extensions.py，含 pyanet-fp32 实验提示）
# 4. 对齐器音频特征合并走 CPU（modeling_qwen3_asr.py）
# 5. 说话人 pyanet-fp32 模式（qwen3_speaker_diarizer.py / serve.py）：
#    只搬 segmentation、保持 FP32、不装 LSTM 包装、失败自动回退
#
# 用法：
#   docker build -f Dockerfile -t qwen3-asr-offline:ascend-310p-stagelog .
#   docker tag qwen3-asr-offline:ascend-310p-stagelog qwen3-asr-offline:ascend-310p
#   docker update --restart=no qwen3-asr && docker rm -f qwen3-asr
#   sh /root/start_sh/start_qwen3_asr.sh
#
# 不要写 `# syntax=docker/dockerfile:1`（内网会去 Docker Hub 拉前端镜像）。

ARG BASE_IMAGE=qwen3-asr-offline:ascend-310p
FROM ${BASE_IMAGE}

COPY qwen_asr/service/middleware.py /tmp/patch/middleware.py
COPY qwen_asr/service/ascend_app.py /tmp/patch/ascend_app.py
COPY qwen_asr/service/extensions.py /tmp/patch/extensions.py
COPY qwen_asr/service/device.py /tmp/patch/device.py
COPY qwen_asr/inference/qwen3_speaker_diarizer.py /tmp/patch/diarizer.py
COPY qwen_asr/cli/serve.py /tmp/patch/serve.py
COPY qwen_asr/core/transformers_backend/modeling_qwen3_asr.py /tmp/patch/modeling.py

RUN set -e; \
    PKG="$(python3 -c "import importlib.util as u; print(u.find_spec('qwen_asr').submodule_search_locations[0])")"; \
    echo "[patch] qwen_asr at ${PKG}"; \
    cp /tmp/patch/middleware.py "${PKG}/service/middleware.py"; \
    cp /tmp/patch/ascend_app.py "${PKG}/service/ascend_app.py"; \
    cp /tmp/patch/extensions.py "${PKG}/service/extensions.py"; \
    cp /tmp/patch/device.py "${PKG}/service/device.py"; \
    cp /tmp/patch/diarizer.py "${PKG}/inference/qwen3_speaker_diarizer.py"; \
    cp /tmp/patch/serve.py "${PKG}/cli/serve.py"; \
    cp /tmp/patch/modeling.py "${PKG}/core/transformers_backend/modeling_qwen3_asr.py"; \
    grep -q 'segment 阶段耗时' "${PKG}/service/middleware.py" && echo "[patch] stage timing: segment"; \
    grep -q '_ensure_package_logging' "${PKG}/service/ascend_app.py" && echo "[patch] package logging handler"; \
    grep -q 'devices: Optional\[Iterable\[str\]\]' "${PKG}/service/device.py" && echo "[patch] multi-device empty_cache"; \
    grep -q 'diarizer_npu_ops_state' "${PKG}/service/extensions.py" && echo "[patch] live diarizer state"; \
    grep -q '_merge_audio_features' "${PKG}/core/transformers_backend/modeling_qwen3_asr.py" && echo "[patch] aligner CPU merge"; \
    grep -q 'pyanet-fp32' "${PKG}/inference/qwen3_speaker_diarizer.py" && echo "[patch] diarizer pyanet-fp32"; \
    grep -q 'pyanet-fp32' "${PKG}/cli/serve.py" && echo "[patch] serve pyanet-fp32"; \
    python3 -m compileall -q "$PKG"; \
    rm -rf /tmp/patch; \
    echo "[patch] OK"

LABEL org.qwen-asr.patch="stage-logging+multi-device-cache+aligner-cpu-merge+diarizer-fp32"
