# 增量补丁镜像：基于服务器上已有的 Ascend 镜像，替换两个修复文件。
#
# 修复 1：--middleware 入口路径（vLLM 0.23 按最后一个点号拆分）
# ------------------------------------------------------------------
# vLLM 0.23 的解析逻辑（vllm/entrypoints/openai/api_server.py）：
#     module_path, object_name = middleware.rsplit(".", 1)
#     imported = getattr(importlib.import_module(module_path), object_name)
# 旧镜像 `qwen_asr.service.ascend_app:QwenAsrMiddleware` 会被拆成
# module="qwen_asr.service"、attr="ascend_app:QwenAsrMiddleware" → AttributeError。
# 补丁改为点号形式：qwen_asr.service.ascend_app.QwenAsrMiddleware
#
# 修复 2：build_alignment 的 RoPE KeyError: 'default'（transformers 5.x）
# ------------------------------------------------------------------
# transformers 5.x 的 ROPE_INIT_FUNCTIONS 只保留 scaling 类型
# （linear/dynamic/yarn/longrope/llama3/proportional），**删除了 "default"**；
# 旧代码 `ROPE_INIT_FUNCTIONS[self.rope_type]` 在加载 Qwen3-ForcedAligner 时抛
# KeyError: 'default'（日志里表现为 "扩展模型加载/显存启动校验失败: 'default'"）。
# 补丁改为读 `rope_parameters`（5.x）/`rope_scaling`（4.x），default 回退本地实现。
#
# 用法（在服务器上，与本 Dockerfile 同级目录）：
#   docker build -f Dockerfile -t qwen3-asr-offline:ascend-310p-fix .
#   docker tag qwen3-asr-offline:ascend-310p-fix qwen3-asr-offline:ascend-310p
#   docker update --restart=no qwen3-asr && docker rm -f qwen3-asr
#   sh /path/to/start_qwen3_asr.sh
#
# 注意：这里**不要**写 `# syntax=docker/dockerfile:1`——BuildKit 会去 Docker Hub
# 拉取 syntax 镜像，内网/离线环境会直接失败（实测 auth.docker.io 超时）。

ARG BASE_IMAGE=qwen3-asr-offline:ascend-310p
FROM ${BASE_IMAGE}

COPY qwen_asr/cli/serve.py /tmp/patch/serve.py
COPY qwen_asr/core/transformers_backend/modeling_qwen3_asr.py /tmp/patch/modeling_qwen3_asr.py

RUN set -e; \
    PKG="$(python3 -c "import importlib.util as u; print(u.find_spec('qwen_asr').submodule_search_locations[0])")"; \
    echo "[patch] qwen_asr at ${PKG}"; \
    cp /tmp/patch/serve.py "${PKG}/cli/serve.py"; \
    cp /tmp/patch/modeling_qwen3_asr.py "${PKG}/core/transformers_backend/modeling_qwen3_asr.py"; \
    python3 -c "import ast, pathlib; p='${PKG}/cli/serve.py'; t=ast.parse(pathlib.Path(p).read_text(encoding='utf-8')); v=[ast.literal_eval(n.value) for n in t.body if isinstance(n, ast.Assign) and any(getattr(x, 'id', '') == 'MIDDLEWARE_TARGET' for x in n.targets)]; assert v == ['qwen_asr.service.ascend_app.QwenAsrMiddleware'], v; print('[patch] MIDDLEWARE_TARGET =', v[0])"; \
    python3 -c "import pathlib; s=pathlib.Path('${PKG}/core/transformers_backend/modeling_qwen3_asr.py').read_text(encoding='utf-8'); assert '_compute_default_rope_parameters_compat' in s and 'ROPE_INIT_FUNCTIONS.get(self.rope_type)' in s; print('[patch] rope compat present')"; \
    python3 -m compileall -q "$PKG"; \
    rm -rf /tmp/patch; \
    echo "[patch] OK"

# 说明：不做 import 冒烟——构建容器没有 CANN 驱动，import torch/qwen_asr 会触发
# torch_npu 加载失败；上面已用 AST/文本校验常量与关键实现 + compileall 校验语法。
LABEL org.qwen-asr.patch="middleware-dotted-import-path+rope-default-fallback"
