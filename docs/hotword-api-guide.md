# 热词接口使用手册（含批量转写）

面向"批量转写时给每段音频注入热词"的场景。

**一句话机制**：本服务没有独立的热词参数，热词走 OpenAI 兼容的 `prompt` 字段，
服务端把它作为 **system message** 拼进 chat template 后再送 vLLM。因此它是
**软偏置**（引导解码倾向），不是强制词表——不保证一定识别成你给的写法。

相关文档：`docs/ascend-deployment-guide.md`（部署/参数/验证/故障排查）。

---

## 1. 接口总览

| 项 | 值 |
|---|---|
| 端点 | `POST /v1/audio/transcriptions` |
| 编码 | `multipart/form-data` |
| **热词字段** | **`prompt`**（字符串） |
| 批量端点 | **无**——批量 = 客户端并发调用本端点 |

> **没有批量端点。** 服务端一次只处理一个音频。批量场景需由客户端并发循环调用，
> 并发数受服务端调度器约束，见 §5。

---

## 2. 快速上手

### 2.1 curl

```bash
curl -X POST http://<host>:8000/v1/audio/transcriptions \
  -F "file=@/data/audio/2026-0801-001.mp3" \
  -F "model=qwen3-asr" \
  -F "language=zh" \
  -F "prompt=交警执法现场录音
交警支队
身份证
驾驶证
行驶证
酒精测试" \
  -F "timestamp_granularities[]=segment"
```

换行可直接写在 `-F` 参数值里（shell 引号内）。用脚本传更省事，见 §2.2 与 §5.3。

### 2.2 Python（单条）

```python
import requests

URL = "http://<host>:8000/v1/audio/transcriptions"

# 与前端热词框一致：每行一个
HOTWORDS = """交警执法现场录音
交警支队
身份证
驾驶证
行驶证
酒精测试"""

with open("/data/audio/001.mp3", "rb") as f:
    r = requests.post(URL, files={"file": f}, data={
        "model": "qwen3-asr",
        "language": "zh",
        "prompt": HOTWORDS,
        "timestamp_granularities[]": "segment",   # 键名必须带方括号
    }, timeout=1800)
r.raise_for_status()
result = r.json()

print(result["text"])
for seg in result["segments"]:
    print(f"[{seg['start']:.2f}-{seg['end']:.2f}] {seg['speaker']}: {seg['text']}")
```

---

## 3. 字段说明

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `model` | string | 是 | 须匹配 `--served-model-name`（默认 `qwen3-asr`） |
| `file` | file | 二选一 | 音频文件（multipart 文件部分） |
| `audio_url` | string | 二选一 | 音频 **公网 https** URL，见下方警告 |
| `language` | string | 否 | `zh`/`en` 或语言名；缺省自动检测 |
| **`prompt`** | **string** | **否** | **热词/上下文提示** |
| `timestamp_granularities[]` | string[] | 否 | 填 `segment` 启用扩展管线（时间戳 + 说话人） |
| `response_format` | string | 否 | `json`（默认）/ `text` / `verbose_json`；**segment 模式固定 `json`** |
| `min_speakers` / `max_speakers` | int | 否 | 说话人数约束，仅 segment 模式有效 |

> **`audio_url` 在内网环境基本不可用。** 服务端做 SSRF 校验：强制 `https`，且
> `getaddrinfo` 解析出的**任一** IP 命中内网/环回/链路本地即拒绝（`middleware.py`
> `check_audio_url`）。内网文件服务器通常是 `http` + 内网 IP，两个条件都不满足。
> **批量转写请一律用 `file` 上传。**

---

## 4. 热词怎么写

### 4.1 格式：每行一个（与前端一致）

热词是**原样**进 system message 的，服务端不做任何解析或拆分。因此换行、逗号、
自然语言三种写法**机制上完全等价**，都由模型自行理解。

按前端热词框的习惯，用**每行一个**即可：

```
Qwen3-ASR
device_map
FP16 inference
通义听悟
```

要点：

- **一行一个词或短语**，短语可含空格（如 `FP16 inference`）；
- 需要场景信息时，首行写一句描述，后面接词表：
  ```
  交警执法现场录音
  交警支队
  身份证
  驾驶证
  行驶证
  ```
- **不要写成指令句**（如"请识别出以下词汇："）——那会让模型把热词当成要输出的内容，
  诱发幻觉插入（见 §8 #5）。陈述式或纯词表都安全。

> 批量转写时，直接把前端热词框里的文本原样传给 `prompt` 即可，包括其中的换行符。
> multipart 表单字段可以安全承载换行，无需转成逗号分隔。

### 4.2 数量与长度

**没有个数限制**——代码不做任何校验，只受模型上下文窗口约束（见 §6）。
但效果上：

- 建议**十几个到几十个词、总长一二百字**起步；
- 堆几百个词会导致注意力稀释，边际收益递减；
- 存在**幻觉插入**风险：模型可能把热词塞进不相关位置。执法场景要重点检查这条——
  凭空多出一个"交警支队"比识别错更麻烦。

### 4.3 固定热词的处理

如果你们的热词是**固定词表**，当前只能每个请求都传一遍（`prompt` 是请求级参数，
服务启动参数里没有对应的 context 默认值）。热词文本通常只有几百字节，重复传输
开销可忽略。

若热词很长（数千字以上）且固定，可考虑让我加一个服务级默认 context 启动参数，
避免每次重复传输——有需要请提。

---

## 5. 批量转写

### 5.1 服务端并发能力（决定客户端开多少并发）

| 模式 | 并发上限 | 来源 |
|---|---|---|
| **segment 模式**（带 `timestamp_granularities[]=segment`） | `--max-concurrent-tasks`，**默认 2** | GPU 显存感知 FIFO 调度器 |
| 标准模式（不带粒度参数） | `--align-batch-size`，**默认 4** | ASR 分块信号量 |

segment 模式走**全局单一 FIFO 队列**，队首阻塞：队首任务检查其涉及的全部加速器
设备（`npu:N` / `cuda:N`），任一空闲显存不足就继续等待（`scheduler.py`）。超过并发的请求**不会报错**，
而是排队。

**因此客户端并发开太大没有意义**——只会让连接挂着排队，白占客户端线程与服务端
socket。建议：

- 客户端并发 ≈ 服务端 `max_concurrent_tasks`（默认 2），或略高（3~4）用于填充队列；
- 想提高吞吐，先调服务端的 `--max-concurrent-tasks`，前提是显存够（见下）。

### 5.2 提高并发前的显存核算

单任务瞬态显存需求（`scheduler.py`）：

```
对齐阶段：512 MB + 256 MB × align_batch_size      # 默认 4 → 1536 MB
说话人识别：256 MB + 0.0625 MB/s × 音频时长        # 3600s → 481 MB
```

另需每设备 `gpu_reserve_mb` 安全余量（默认 1024 MB）。

以双设备配置（`--aligner-device npu:1 --diarizer-device npu:1`）为例，
aligner 与 diarizer 同在 npu:1，单任务约 **2 GB**：

```
可跑并发 ≈ (npu:1 空闲显存 - gpu_reserve_mb) / 单任务需求
```

调参示例（先 `npu-smi info` 看 npu:1 实际空闲）：

```bash
    --max-concurrent-tasks 4 \
    --gpu-reserve-mb 1024
```

**不要只看公式**——先按 §5.4 观察队列与显存，逐步加压。

### 5.3 完整批量脚本（可直接用）

```python
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter

URL = "http://<host>:8000/v1/audio/transcriptions"
MODEL = "qwen3-asr"
AUDIO_DIR = Path("/data/audio")
OUT_DIR = Path("/data/out")
WORKERS = 2                 # ≈ 服务端 --max-concurrent-tasks
TIMEOUT = 3600              # 长音频很慢：3600s 音频实测约 15~20 分钟
MAX_RETRY = 2

# 热词：一次构造，全批次复用（每行一个，与前端热词框保持一致）
HOTWORDS = """交警执法现场录音
交警支队
身份证
驾驶证
行驶证
酒精测试
违法行为
张三"""

_local = threading.local()


def session():
    """每线程独立 Session（requests.Session 非线程安全）+ 连接池复用。"""
    s = getattr(_local, "s", None)
    if s is None:
        s = requests.Session()
        adapter = HTTPAdapter(pool_connections=4, pool_maxsize=4)
        s.mount("http://", adapter)
        s.mount("https://", adapter)
        _local.s = s
    return s


def transcribe(path: Path, retry: int = MAX_RETRY):
    out = OUT_DIR / f"{path.stem}.json"
    if out.exists():                      # 断点续传：已完成则跳过
        return path, "skip", None
    data = {
        "model": MODEL,
        "language": "zh",
        "prompt": HOTWORDS,
        "timestamp_granularities[]": "segment",
    }
    last = None
    for attempt in range(retry + 1):
        try:
            with open(path, "rb") as f:
                r = session().post(URL, files={"file": f}, data=data, timeout=TIMEOUT)
            r.raise_for_status()
            result = r.json()
            out.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                           encoding="utf-8")
            return path, "ok", None
        except requests.exceptions.HTTPError as exc:
            # 4xx 是参数/音频问题，重试无意义
            status = exc.response.status_code if exc.response is not None else 0
            if 400 <= status < 500:
                return path, "fail", f"HTTP {status}: {exc.response.text[:200]}"
            last = exc
        except Exception as exc:                     # 超时/连接中断：重试
            last = exc
    return path, "fail", str(last)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in AUDIO_DIR.iterdir()
                   if p.suffix.lower() in {".mp3", ".wav", ".m4a", ".flac", ".mp4"})
    print(f"待转写 {len(files)} 个，并发 {WORKERS}")

    ok = fail = skip = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(transcribe, p) for p in files]
        for i, fut in enumerate(as_completed(futs), 1):
            path, status, err = fut.result()
            if status == "ok":
                ok += 1
            elif status == "skip":
                skip += 1
            else:
                fail += 1
                print(f"  [失败] {path.name}: {err}")
            if i % 10 == 0 or i == len(files):
                print(f"  进度 {i}/{len(files)}  ok={ok} skip={skip} fail={fail}")

    print(f"完成：ok={ok} skip={skip} fail={fail}")


if __name__ == "__main__":
    main()
```

要点：

- **每线程独立 `Session`**——`requests.Session` 非线程安全，但复用连接池能省掉
  每次 TCP + TLS 握手；
- **断点续传**——结果按文件名落盘，重跑时跳过已完成项，长批次中断后不用从头来；
- **4xx 不重试**——参数错/音频损坏重试多少次都一样；只有超时/连接错误才重试；
- **`timeout` 必须给足**——长音频处理时间远超直觉，实测 196s 音频耗时 61s，
  3600s 音频可达 15~20 分钟。

### 5.4 批量期间观测队列

```bash
curl -s http://<host>:8000/health/detail | python3 -m json.tool
```

返回结构（`scheduler.stats()`）：

```json
{
  "runningTasks": 2,
  "queuedTasks": 5,
  "maxConcurrentTasks": 2,
  "gpuReserveMb": 1024,
  "devices": [
    {"device": "npu:0", "role": "vllm+aligner", "deviceVendor": "npu", "freeVramMb": 3210, "totalVramMb": 65536},
    {"device": "npu:1", "role": "diarizer",     "deviceVendor": "npu", "freeVramMb": 18240, "totalVramMb": 65536}
  ]
}
```

关注：

| 字段 | 含义 | 判断 |
|---|---|---|
| `queuedTasks` | 排队任务数 | 持续 > 0 说明客户端并发超过了服务端能力，加大并发无收益 |
| `runningTasks` | 正在执行数 | 应 ≤ `maxConcurrentTasks` |
| `maxConcurrentTasks` | 服务端并发上限 | 想提吞吐需调 `--max-concurrent-tasks` 重启 |
| `devices[].freeVramMb` | 各设备空闲显存（cpu 设备为 `null`） | 接近 `gpuReserveMb` 说明已到显存瓶颈 |

同时 `npu-smi info -t usage` 看 NPU 利用率：利用率未满且 `queuedTasks` 为 0，
说明还有加压空间。

---

## 6. 限制

| 层面 | 值 | 出处 |
|---|---|---|
| 热词个数 | **无限制**（代码不校验） | `context = form.get("prompt") or ""` |
| 输入硬上限 | 65536 tokens | 模型 `config.json` → `text_config.max_position_embeddings` |
| 输出上限 | 4096 tokens/块（硬编码，请求改不了） | `SamplingParams(max_tokens=4096)` |
| 单音频时长 | 3600s（`--max-audio-seconds`） | 超出返回 400 |
| 单音频体积 | 500MB（`--max-audio-bytes`） | 超出返回 400 |

**热词长度不是瓶颈**——65536 tokens 对热词绰绰有余，真正的约束是 §4.2 的效果问题。

### 长音频分块时热词是否持续生效

**是。** 服务端按块切分后，**每一块都重新注入一次 context**：

- 标准模式：1200s/块（`middleware.py:_run_standard`）
- segment 模式：180s/块（`middleware.py:_run_asr_align`）

两个模式的 `build_asr_prompt(processor, context, force_language)` 都在块循环内调用，
所以热词全程有效，不存在"只有开头生效"的问题。

---

## 7. 效果验证（上线前必做）

同一批音频跑两组：**带 `prompt`** vs **不带**，对比三项：

1. **目标词准确率**——热词里的专有名词识别对了多少（字符错误率 CER）；
2. **误报率**——有没有凭空多出热词（这条最关键）；
3. **非热词部分有没有退化**——最容易忽略，热词可能把别处带偏。

建议拿 20~30 段真实录音做，别只用一两段下结论。

> 若验证发现软偏置效果不够（例如人名、地名错一个字都不行），说明需要**硬约束**。
> 当前架构做不到（无 CTC/WFST 热词解码、无输出强制替换）。可选：
> ① 在 ASR 输出上做同音/近音映射后处理，确定性最高；② 外挂检索式热词方案，
> 但要动代码且引入新依赖。

---

## 8. 故障排查

### #1 热词"没效果"

先确认字段有没有真的传到：

- 键名是 `prompt`（不是 `hotwords`/`hotword`/`context`）；
- 走的是 `data=` 而不是塞进 `files=`（部分客户端塞错位置会被当文件）；
- `segment` 模式下 `response_format` 必须是 `json`，否则 400。

再按 §7 做 A/B——软偏置本来就存在"看起来没生效"的情况，需要量化对比才能判断。

### #2 批量跑到一半大量超时

- 客户端并发 > 服务端能力，请求在 FIFO 队列里排队（不报错，直到客户端超时）。
  调低 `WORKERS` 或调高 `--max-concurrent-tasks`；
- `timeout` 给太短，见 §5.3。

### #3 `audio_url` 报"解析到内网/环回等受限地址"

符合预期，见 §3 警告。改用 `file` 上传。

### #4 长音频返回 400 "音频时长 Xs 超过上限"

调 `--max-audio-seconds`（默认 3600）。注意同步评估 §6 的输出 4096 tokens/块限制
与显存。

### #5 热词后出现重复/幻觉文本

热词过多或写法像"指令"（例如写成"请识别出以下词汇："）会诱发模型把热词当作
要输出的内容。改回 §4.1 的陈述式写法，并减少词数。
