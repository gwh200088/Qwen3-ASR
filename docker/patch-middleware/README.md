# patch-middleware：Ascend 镜像增量补丁（middleware 路径 + RoPE 兼容）

## 1. 这个补丁解决什么

已部署镜像（`qwen3-asr-offline:ascend-310p`）在 310P 上有两个顺序暴露的问题：

### 问题 1：`--middleware` 入口路径写错（已修复过一次）

```text
(APIServer pid=1) AttributeError: module 'qwen_asr.service' has no attribute 'ascend_app:QwenAsrMiddleware'
(APIServer pid=1) [ERROR] ... ERR99999 UNKNOWN applicaiton exception
```

vLLM 0.23 按**最后一个点号**拆分（`vllm/entrypoints/openai/api_server.py`）：

```python
module_path, object_name = middleware.rsplit(".", 1)
imported = getattr(importlib.import_module(module_path), object_name)
```

旧值 `qwen_asr.service.ascend_app:QwenAsrMiddleware` 被拆成
`module="qwen_asr.service"`、`attr="ascend_app:QwenAsrMiddleware"` → 必然 `AttributeError`。

### 问题 2：`KeyError: 'default'`（本次新修复）

middleware 修好、扩展开始加载后，对齐器（Qwen3-ForcedAligner）加载失败：

```text
File ".../qwen_asr/core/transformers_backend/modeling_qwen3_asr.py", line 817, in __init__
    self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]
KeyError: 'default'
RuntimeError: qwen-asr-serve 扩展模型加载/显存启动校验失败，服务终止启动: 'default'
```

原因：**transformers 5.x（基座 5.5.4）的 `ROPE_INIT_FUNCTIONS` 删除了 `"default"` 键**，
只保留 `linear / dynamic / yarn / longrope / llama3 / proportional`；官方模型改为在各自
`RotaryEmbedding` 里内置默认实现。旧代码直接用下标取 `"default"` → `KeyError`。

补丁改为：

- 读 `config.rope_parameters`（5.x）/ `config.rope_scaling`（4.x）；
- `"default"`（及未知类型）回退本地实现 `_compute_default_rope_parameters_compat`
  （与 5.5.4 官方 `compute_default_rope_parameters` 等价）；
- `mrope_section` 从配置读，缺省 `[24, 20, 20]`。

## 2. 包内容

```text
patch-middleware/
├── Dockerfile
├── README.md
└── qwen_asr/
    ├── cli/
    │   └── serve.py                                  # 修复 1（middleware 点号路径）
    └── core/
        └── transformers_backend/
            └── modeling_qwen3_asr.py                 # 修复 2（RoPE default 回退）
```

镜像内目标路径由 Dockerfile 通过 `importlib.util.find_spec("qwen_asr")` 动态定位，
不写死 Python 版本。

## 3. 前置条件

- 服务器上**已有**镜像（默认 tag `qwen3-asr-offline:ascend-310p`）；
- 普通 `docker build` 即可，**不需要 buildx**；
- 在 arm64（310P 服务器）上直接构建；基础镜像已是 arm64；
- 内网无法访问 Docker Hub：Dockerfile **没有** `# syntax=docker/dockerfile:1`
  （该指令会让 BuildKit 去 `auth.docker.io` 拉前端镜像，内网必失败）。

## 4. 构建

```bash
cd /root
unzip -o patch-middleware-310p.zip -d patch-middleware
cd patch-middleware

# 默认 BASE_IMAGE=qwen3-asr-offline:ascend-310p
docker build -f Dockerfile -t qwen3-asr-offline:ascend-310p-fix .
```

tag 不同则覆盖：

```bash
docker build -f Dockerfile \
  --build-arg BASE_IMAGE=qwen3-asr-offline:ascend-310p-arm64 \
  -t qwen3-asr-offline:ascend-310p-fix .
```

成功日志：

```text
[patch] qwen_asr at /usr/local/python3.12.13/lib/python3.12/site-packages/qwen_asr
[patch] MIDDLEWARE_TARGET = qwen_asr.service.ascend_app.QwenAsrMiddleware
[patch] rope compat present
[patch] OK
```

## 5. 镜像内验证（启动前）

```bash
IMG=qwen3-asr-offline:ascend-310p-fix

# 5.1 middleware 常量
docker run --rm --entrypoint grep $IMG -n "MIDDLEWARE_TARGET =" \
  /usr/local/python3.12.13/lib/python3.12/site-packages/qwen_asr/cli/serve.py
# 期望：MIDDLEWARE_TARGET = "qwen_asr.service.ascend_app.QwenAsrMiddleware"

# 5.2 RoPE 兼容实现存在
docker run --rm --entrypoint grep $IMG -n "ROPE_INIT_FUNCTIONS.get(self.rope_type)" \
  /usr/local/python3.12.13/lib/python3.12/site-packages/qwen_asr/core/transformers_backend/modeling_qwen3_asr.py
# 期望：出现 1 行（不是下标取值）

# 5.3 用真实 aligner 配置构造 RoPE（可选，需要能挂载模型目录）
#     在服务器上用对应模型路径替换 /models/Qwen3-ForcedAligner-0.6B
docker run --rm --platform linux/arm64 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  -v /models/Qwen3-ForcedAligner-0.6B:/m:ro \
  --entrypoint python3 $IMG -c "
import sys, types
sys.modules.setdefault('torch_npu', types.ModuleType('torch_npu'))
from transformers import AutoConfig
from qwen_asr.core.transformers_backend import Qwen3ASRConfig
from qwen_asr.core.transformers_backend.modeling_qwen3_asr import Qwen3ASRThinkerTextRotaryEmbedding
AutoConfig.register('qwen3_asr', Qwen3ASRConfig)
tc = AutoConfig.from_pretrained('/m').thinker_config.text_config
emb = Qwen3ASRThinkerTextRotaryEmbedding(tc)
print('ROPE_OK', tuple(emb.inv_freq.shape), float(emb.attention_scaling), emb.mrope_section)
"
# 期望：ROPE_OK (64,) 1.0 [24, 20, 20]
```

> 5.3 里的 `sys.modules.setdefault('torch_npu', ...)` 是给无 NPU 驱动的临时容器用的桩；
> 在有驱动的服务器上可省略（保留也无副作用）。

## 6. 替换镜像并重建容器

```bash
docker tag qwen3-asr-offline:ascend-310p-fix qwen3-asr-offline:ascend-310p
docker update --restart=no qwen3-asr
docker rm -f qwen3-asr
sh /root/start_sh/start_qwen3_asr.sh
```

> 必须 `rm` 重建容器；仅 `docker restart` 不会切换到新镜像。

## 7. 启动期验证

```bash
docker logs -f qwen3-asr | grep -E "扩展注入方式|QwenAsrMiddleware|设备档位|对齐器就绪|Traceback|KeyError"
```

期望：

```text
扩展注入方式：vLLM --middleware qwen3_asr.service.ascend_app.QwenAsrMiddleware（设备档位 310p，主设备 npu:0）
QwenAsrMiddleware 开始加载扩展：model=/models/Qwen3-ASR-1.7B，档位=310p，主设备=npu:0；探测={...}
QwenAsrMiddleware 就绪
设备档位 310p：分块 ASR 120s / 对齐 120s，max_asr_tokens=512，aligner_dtype=float16，...
对齐器就绪: ...（加载路径 device_map/manual_to；实测 device=npu:0 dtype=torch.float16）
```

不应再出现 `KeyError: 'default'` 或 `has no attribute 'ascend_app:QwenAsrMiddleware'`。

## 8. 接口验证

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/health/detail

# 标准转写
curl -s -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -F "file=@/tmp/test.wav" -F "model=qwen3-asr" -F "response_format=json"

# segment（时间戳 + 说话人）
curl -s -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -F "file=@/tmp/test.wav" -F "model=qwen3-asr" \
  -F "timestamp_granularities[]=segment" -F "response_format=json"
```

判据：HTTP 200、文本非空；segment 的 `segments[]` 时间单调递增；日志无 Traceback。

## 9. 回滚

```bash
docker update --restart=no qwen3-asr && docker rm -f qwen3-asr
# 用原始镜像 tag 重新启动（会回到已知故障状态，仅供排查）
sh /root/start_sh/start_qwen3_asr.sh
```

## 10. 常见问题

| 现象 | 原因 | 处理 |
|---|---|---|
| 构建报 `failed to fetch oauth token ... auth.docker.io` | Dockerfile 出现了 `# syntax=docker/dockerfile:1` | 删除该行 |
| `docker build` 找不到基础镜像 | tag 与默认值不同 | `--build-arg BASE_IMAGE=<实际 tag>` |
| 启动仍报 `ascend_app:QwenAsrMiddleware` | 没有 `rm` 旧容器 | `docker rm -f` 后用脚本重建 |
| 启动仍报 `KeyError: 'default'` | 只打了一个文件 / 用了旧镜像 | 确认 `5.2` 的 grep 命中；确认容器是新镜像 |
| 启动日志无 `QwenAsrMiddleware` 字样 | 扩展被禁用（`--forced-aligner ""` / `--diarizer ""`） | 检查启动脚本参数 |
| `container name already in use` | 旧容器未删除 | `docker rm -f qwen3-asr` |

## 11. 备注

- 本目录是**一次性过渡包**；后续重新构建的整包镜像已包含这两处修复，届时应删除本目录，
  避免 `serve.py` / `modeling_qwen3_asr.py` 副本与仓库源码漂移。
- 仓库端同步改动：
  - `qwen_asr/cli/serve.py`：点号路径 + 注释说明 vLLM 的 `rsplit(".", 1)`；
  - `qwen_asr/core/transformers_backend/modeling_qwen3_asr.py`：RoPE 兼容层；
  - 测试：`tests/test_middleware_target.py`、`tests/test_rope_compat.py`。
