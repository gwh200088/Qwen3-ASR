# patch-middleware：修复 `--middleware` 入口路径的增量补丁镜像

## 1. 这个补丁解决什么

内网 310P 服务器上，容器启动后 APIServer 反复崩溃，日志为：

```text
(APIServer pid=1) Traceback (most recent call last):
(APIServer pid=1) AttributeError: module 'qwen_asr.service' has no attribute 'ascend_app:QwenAsrMiddleware'
(APIServer pid=1) [ERROR] ... ERR99999 UNKNOWN applicaiton exception
```

原因：vLLM 0.23 的 `--middleware` 按**最后一个点号**拆分模块与属性
（`vllm/entrypoints/openai/api_server.py`）：

```python
module_path, object_name = middleware.rsplit(".", 1)
imported = getattr(importlib.import_module(module_path), object_name)
```

旧镜像里 `qwen_asr/cli/serve.py` 写的是冒号形式：

```python
MIDDLEWARE_TARGET = "qwen_asr.service.ascend_app:QwenAsrMiddleware"   # 错
```

于是被拆成 `module="qwen_asr.service"`、`attr="ascend_app:QwenAsrMiddleware"`，
`getattr` 必然失败；容器又是 `--restart unless-stopped`，表现为每 2~3 分钟重启一次、
每次都重新加载 4.4GB 模型。

补丁把它改成点号形式：

```python
MIDDLEWARE_TARGET = "qwen_asr.service.ascend_app.QwenAsrMiddleware"   # 对
```

**只替换一个文件**，不改依赖、不改基座、不需要联网。

## 2. 包内容

```text
patch-middleware/
├── Dockerfile                 # FROM 已有镜像 + 覆盖 serve.py + AST 校验
├── README.md                  # 本文档
└── qwen_asr/
    └── cli/
        └── serve.py           # 修复后的文件（与仓库 docker/patch-middleware 同源）
```

镜像内目标路径由 Dockerfile 动态定位（`importlib.util.find_spec("qwen_asr")`），
不写死 Python 版本，因此 3.12 / 3.11 的基座都能用。

## 3. 前置条件

- 服务器上**已有**可用的 Ascend 镜像（即之前上传并 `docker load` 的那个），
  默认 tag 为 `qwen3-asr-offline:ascend-310p`；
- `docker` 可用（普通 `docker build` 即可，**不需要 buildx**）；
- 架构匹配：在 310P/arm64 服务器上直接构建即可（基础镜像已是 arm64）；
- 内网无法访问 Docker Hub：Dockerfile 刻意**没有** `# syntax=docker/dockerfile:1`
  （该指令会让 BuildKit 去 `auth.docker.io` 拉前端镜像，内网必失败）。

## 4. 构建

```bash
# 1) 解压（Windows 打的 zip；服务器无 unzip 时可用 python3 -m zipfile）
cd /root
unzip -o patch-middleware-310p.zip -d patch-middleware
cd patch-middleware

# 2) 构建（默认 BASE_IMAGE=qwen3-asr-offline:ascend-310p）
docker build -f Dockerfile -t qwen3-asr-offline:ascend-310p-fix .
```

如果服务器上的镜像 tag 不同（例如保留了 `-arm64` 后缀、或改过名），显式覆盖：

```bash
docker build -f Dockerfile \
  --build-arg BASE_IMAGE=qwen3-asr-offline:ascend-310p-arm64 \
  -t qwen3-asr-offline:ascend-310p-fix .
```

构建成功的标志（最后几行）：

```text
[patch] qwen_asr at /usr/local/python3.12.13/lib/python3.12/site-packages/qwen_asr
[patch] MIDDLEWARE_TARGET = qwen_asr.service.ascend_app.QwenAsrMiddleware
[patch] OK
```

> 若看到 `failed to fetch oauth token ... auth.docker.io`：说明 Dockerfile 里被加回了
> `# syntax=...`，删掉该行即可。

## 5. 镜像内验证（构建后、启动前）

```bash
# 5.1 常量必须是点号形式
docker run --rm --entrypoint grep qwen3-asr-offline:ascend-310p-fix -n "MIDDLEWARE_TARGET =" \
  /usr/local/python3.12.13/lib/python3.12/site-packages/qwen_asr/cli/serve.py
# 期望：MIDDLEWARE_TARGET = "qwen_asr.service.ascend_app.QwenAsrMiddleware"

# 5.2 模块/属性可解析（不 import vllm，避免无驱动环境下 torch_npu 加载失败）
docker run --rm --entrypoint python3 qwen3-asr-offline:ascend-310p-fix -c "
import importlib.util as u, ast, pathlib
p = u.find_spec('qwen_asr').submodule_search_locations[0] + '/cli/serve.py'
t = ast.parse(pathlib.Path(p).read_text(encoding='utf-8'))
v = [ast.literal_eval(n.value) for n in t.body
     if isinstance(n, ast.Assign) and any(getattr(x, 'id', '') == 'MIDDLEWARE_TARGET' for x in n.targets)]
assert v == ['qwen_asr.service.ascend_app.QwenAsrMiddleware'], v
mod, attr = v[0].rsplit('.', 1)
print('OK', mod, '->', attr)
"
```

## 6. 替换镜像并重建容器

```bash
# 6.1 覆盖原 tag（启动脚本里用的是原 tag，无需改脚本）
docker tag qwen3-asr-offline:ascend-310p-fix qwen3-asr-offline:ascend-310p

# 6.2 停掉旧容器（先关闭重启策略，避免边删边起）
docker update --restart=no qwen3-asr
docker rm -f qwen3-asr

# 6.3 用原启动脚本重建容器（示例路径按实际替换）
sh /root/start_sh/start_qwen3_asr.sh
```

> 必须 `rm` 重建容器；仅 `docker restart` 不会切换到新镜像。

## 7. 启动期验证

```bash
docker logs -f qwen3-asr | grep -E "扩展注入方式|QwenAsrMiddleware|设备档位|对齐器就绪|Traceback"
```

期望看到：

```text
扩展注入方式：vLLM --middleware qwen3_asr.service.ascend_app.QwenAsrMiddleware（设备档位 310p，主设备 npu:0）
QwenAsrMiddleware 开始加载扩展：model=/models/Qwen3-ASR-1.7B，档位=310p，主设备=npu:0；探测={...}
QwenAsrMiddleware 就绪
设备档位 310p：分块 ASR 120s / 对齐 120s，max_asr_tokens=512，aligner_dtype=float16，...
对齐器就绪: ...（加载路径 device_map；实测 device=npu:0 dtype=torch.float16）
```

不应再出现 `AttributeError: ... has no attribute 'ascend_app:QwenAsrMiddleware'`。

## 8. 接口验证

```bash
# 8.1 健康检查
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/health/detail   # 含 deviceProfile/deviceVendor/asrChunkSeconds/degradedDevices

# 8.2 标准转写
curl -s -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -F "file=@/tmp/test.wav" -F "model=qwen3-asr" -F "response_format=json"

# 8.3 segment（时间戳 + 说话人；需 --forced-aligner/--diarizer 已启用）
curl -s -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -F "file=@/tmp/test.wav" -F "model=qwen3-asr" \
  -F "timestamp_granularities[]=segment" -F "response_format=json"
```

判据：HTTP 200、文本非空；segment 返回 `segments[]` 且时间单调递增；日志无 Traceback。

## 9. 回滚

补丁只改了容器镜像层，回滚到原镜像即可：

```bash
docker tag qwen3-asr-offline:ascend-310p-arm64 qwen3-asr-offline:ascend-310p   # 或原始 tag
docker update --restart=no qwen3-asr && docker rm -f qwen3-asr
sh /root/start_sh/start_qwen3_asr.sh
```

（回滚后 middleware 仍会因冒号路径崩溃，仅用于临时排查。）

## 10. 常见问题

| 现象 | 原因 | 处理 |
|---|---|---|
| 构建报 `failed to fetch oauth token ... auth.docker.io` | Dockerfile 里出现了 `# syntax=docker/dockerfile:1` | 删除该行 |
| `docker build` 找不到基础镜像 | 服务器上的 tag 与默认值不同 | `--build-arg BASE_IMAGE=<实际 tag>` |
| 启动仍报 `ascend_app:QwenAsrMiddleware` | 没有 `rm` 旧容器，仍在用旧镜像 | `docker rm -f` 后用脚本重建容器 |
| 启动日志无 `QwenAsrMiddleware` 字样 | 扩展被禁用（`--forced-aligner ""` 或 `--diarizer ""`） | 检查启动脚本参数 |
| `container name already in use` | 旧容器未删除 | `docker rm -f qwen3-asr` |

## 11. 备注

- 该补丁是**一次性过渡包**；后续整包镜像（重新构建的 `ascend-310p-arm64.tar.gz` / `ascend-910b-arm64.tar.gz`）
  已包含此修复，届时应删除本目录，避免 `serve.py` 副本与仓库源码漂移。
- 仓库端同步改动：`qwen_asr/cli/serve.py`（点号 + 注释说明 vLLM 的 `rsplit(".", 1)` 规则）、
  新增回归测试 `tests/test_middleware_target.py`（按 vLLM 的加载语义真实 import 校验）。
