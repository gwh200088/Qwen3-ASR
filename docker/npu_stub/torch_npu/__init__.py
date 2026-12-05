"""构建期 torch_npu 桩（仅用于无 NPU 驱动的构建容器做导入校验）。

真实运行时不会用到本文件：镜像内不把它放进 site-packages，只在构建期校验步骤
通过 PYTHONPATH 临时挂载，用于验证 `import transformers` / 本仓 transformers 后端
在基座自带 transformers 版本下可导入（构建容器没有 CANN 驱动，torch_npu 会因
libascend_hal.so 缺失而导入失败）。
"""

import torch


class _StubNpu:
    def is_available(self):
        return False

    def device_count(self):
        return 0


if not hasattr(torch, "npu"):
    torch.npu = _StubNpu()

__version__ = "0.0.0-build-stub"
