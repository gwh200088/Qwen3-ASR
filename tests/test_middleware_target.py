"""``serve.MIDDLEWARE_TARGET`` 必须符合 vLLM 0.23 ``--middleware`` 的解析约定。

vLLM 0.23 的加载逻辑（``vllm/entrypoints/openai/api_server.py``）：

    module_path, object_name = middleware.rsplit(".", 1)
    imported = getattr(importlib.import_module(module_path), object_name)

即按**最后一个点号**拆分；写成 ``module:Class`` 会让 vLLM 把 ``Class`` 之前的整串
当作属性名，真机报：
``AttributeError: module 'qwen_asr.service' has no attribute 'ascend_app:QwenAsrMiddleware'``。
"""

import ast
import importlib
import pathlib
import unittest

SERVE_PATH = (
    pathlib.Path(__file__).resolve().parents[1] / "qwen_asr" / "cli" / "serve.py"
)


def _read_middleware_target() -> str:
    """用 AST 从 serve.py 读取常量（避免 import vllm 带来的重依赖）。"""
    tree = ast.parse(SERVE_PATH.read_text(encoding="utf-8"))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if getattr(target, "id", "") == "MIDDLEWARE_TARGET":
                return ast.literal_eval(node.value)
    raise AssertionError("serve.py 中未找到 MIDDLEWARE_TARGET")


class MiddlewareTargetTest(unittest.TestCase):
    def test_uses_dot_separator(self):
        target = _read_middleware_target()
        self.assertNotIn(
            ":" ,
            target,
            "vLLM 0.23 按最后一个 '.' 拆分模块与属性，不能用 'module:Class' 形式",
        )

    def test_resolves_with_vllm_loader_semantics(self):
        target = _read_middleware_target()
        module_path, object_name = target.rsplit(".", 1)
        module = importlib.import_module(module_path)
        obj = getattr(module, object_name)
        from qwen_asr.service.ascend_app import QwenAsrMiddleware

        self.assertIs(obj, QwenAsrMiddleware)


if __name__ == "__main__":
    unittest.main()
