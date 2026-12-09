# 增量补丁镜像：基于服务器上已有的 Ascend 镜像，只替换修复后的 serve.py。
#
# 注意：这里**不要**写 `# syntax=docker/dockerfile:1`——BuildKit 会去 Docker Hub
# 拉取 syntax 镜像，内网/离线环境会直接失败（本次实测报 auth.docker.io 超时）。
#
# 修复内容
# --------
# vLLM 0.23 的 --middleware 解析逻辑（vllm/entrypoints/openai/api_server.py）：
#
#     module_path, object_name = middleware.rsplit(".", 1)
#     imported = getattr(importlib.import_module(module_path), object_name)
#
# 即按**最后一个点号**拆分模块与属性。旧镜像里写的是
# ``qwen_asr.service.ascend_app:QwenAsrMiddleware``，会被拆成
# module=``qwen_asr.service``、attr=``ascend_app:QwenAsrMiddleware``，启动直接
# ``AttributeError: module 'qwen_asr.service' has no attribute
# 'ascend_app:QwenAsrMiddleware'``（APIServer 崩溃 → 容器反复重启）。
#
# 本补丁把常量改成点号形式：``qwen_asr.service.ascend_app.QwenAsrMiddleware``。
#
# 用法（在服务器上，与本 Dockerfile 同级目录）：
#   docker build -f Dockerfile -t qwen3-asr-offline:ascend-310p-fix .
#   docker tag qwen3-asr-offline:ascend-310p-fix qwen3-asr-offline:ascend-310p
#   # 然后删掉旧容器、用原启动脚本重新起（详见命令输出）
#
# 基础镜像名可通过 --build-arg BASE_IMAGE=... 覆盖（默认即服务器上已 retag 的 tag）。

ARG BASE_IMAGE=qwen3-asr-offline:ascend-310p
FROM ${BASE_IMAGE}

# 修复后的 serve.py（仅一个文件；目录结构保留，便于核对来源）
COPY qwen_asr/cli/serve.py /tmp/patch/serve.py

RUN set -e; \
    PKG="$(python3 -c "import importlib.util as u; print(u.find_spec('qwen_asr').submodule_search_locations[0])")"; \
    echo "[patch] qwen_asr at ${PKG}"; \
    cp /tmp/patch/serve.py "${PKG}/cli/serve.py"; \
    python3 -c "import ast, pathlib; p='${PKG}/cli/serve.py'; t=ast.parse(pathlib.Path(p).read_text(encoding='utf-8')); v=[ast.literal_eval(n.value) for n in t.body if isinstance(n, ast.Assign) and any(getattr(x, 'id', '') == 'MIDDLEWARE_TARGET' for x in n.targets)]; assert v == ['qwen_asr.service.ascend_app.QwenAsrMiddleware'], v; print('[patch] MIDDLEWARE_TARGET =', v[0])"; \
    python3 -m compileall -q "$PKG"; \
    rm -rf /tmp/patch; \
    echo "[patch] OK"

# 说明：此处不做 import 冒烟——构建容器没有 CANN 驱动，import torch/qwen_asr 会触发
# torch_npu 加载失败；上面已用 AST 校验常量值 + compileall 校验语法。
LABEL org.qwen-asr.patch="middleware-dotted-import-path"
