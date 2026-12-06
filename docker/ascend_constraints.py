# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
"""构建期依赖护栏：快照基座关键包版本 → 生成 pip constraints → 安装后校验未被改动。

背景：Ascend 基座里的 torch / torch_npu / vllm / vllm-ascend 是**成套适配**的
（例：torch 2.10.0+cpu + torch_npu 2.10.0.post4 + vllm-ascend 0.23.0.post1 硬钉
transformers==5.5.4）。若 pip 在安装本项目额外依赖时被允许升级 torch / numpy /
transformers，会直接破坏 torch_npu 与 vLLM Ascend（本次实测：pyannote 依赖链把
torch 升到 2.15.0、numpy 升到 2.5.5，并拉入 triton 3.9.0，导致 torchcodec
`libtorchcodec_core4.so: undefined symbol`）。

用法：
  python3 ascend_constraints.py snapshot /tmp/base_versions.json
      # 写 /tmp/base_versions.json 与 /tmp/base_versions.json.txt（pip constraints）
  python3 ascend_constraints.py verify /tmp/base_versions.json
      # 任一受保护包版本变化即 exit 1（构建失败）
"""

import importlib.metadata as md
import json
import sys

#: 安装后必须保持不变的基座包（版本漂移即视为破坏基座）。
#: 注意：**不守护 numpy**——pyannote.audio 4.x 的依赖链（pyannote-core 6.x）要求
#: numpy>=2.0，而基座是 1.26.4；vllm / vllm-ascend / torch_npu 对 numpy 均无版本约束，
#: 允许 pip 升级 numpy（实测 torch 栈与 vLLM 不受影响）。真正必须锁死的是 torch 家族
#: 与 transformers（vllm-ascend 0.23.0.post1 硬钉 transformers==5.5.4）。
GUARDED = (
    "torch",
    "torchaudio",
    "torchvision",
    "transformers",
    "tokenizers",
    "torch_npu",
    "triton",
    "triton_ascend",
)

#: 写入 pip constraints 的包（仅这些；torch_npu/triton 只校验不约束，避免 pip 解析失败）
CONSTRAINED = ("torch", "torchaudio", "torchvision", "transformers", "tokenizers")

#: 额外写入 constraints 的**版本区间**（不锁定具体版本，只划定安全范围）。
#: numpy 必须 >=2.0（pyannote-core 6.x / contourpy 1.4），同时必须 <2.4
#: （基座 mistral-common 1.11.7 要求 numpy<2.4），且 <2.6（基座 numba 0.67）。
#: 不加区间时 pip 会装到 2.5.x，导致 `pip3 check` 报 mistral-common 冲突。
EXTRA_CONSTRAINTS = ("numpy>=2.0,<2.4",)

#: 仅记录、不守护的包（版本变化只打印，便于排查）
INFORMATIONAL = ("numpy",)


def snapshot():
    out = {}
    for name in GUARDED + INFORMATIONAL:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None
    return out


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ("snapshot", "verify"):
        raise SystemExit("usage: ascend_constraints.py snapshot|verify <path>")
    mode, path = sys.argv[1], sys.argv[2]

    if mode == "snapshot":
        data = snapshot()
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
        lines = [f"{k}=={data[k]}" for k in CONSTRAINED if data.get(k)]
        lines.extend(EXTRA_CONSTRAINTS)
        with open(path + ".txt", "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        print("[guard] 基座关键版本快照:", data)
        print("[guard] pip constraints:", lines)
        return

    with open(path, encoding="utf-8") as fh:
        before = json.load(fh)
    after = snapshot()
    changed = {
        key: (before.get(key), after.get(key))
        for key in GUARDED
        if before.get(key) != after.get(key)
    }
    informational = {
        key: (before.get(key), after.get(key))
        for key in INFORMATIONAL
        if before.get(key) != after.get(key)
    }
    if informational:
        print("[guard] 观测包版本变化（不阻断）:", informational)
    if changed:
        print("[guard] ERROR 基座关键依赖在安装过程中被改动:", changed)
        raise SystemExit(1)
    print("[guard] OK 基座关键依赖未被改动")


if __name__ == "__main__":
    main()
