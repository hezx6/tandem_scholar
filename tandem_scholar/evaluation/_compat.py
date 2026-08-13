"""
_compat.py — ragas 0.4.3 兼容层（必须最先导入）。

问题：ragas 0.4.3 在模块顶层执行
    `from langchain_community.chat_models.vertexai import ChatVertexAI`
而 langchain-community 0.4+ 已将该模块拆分到独立包 `langchain-google-vertexai`
（community 已被官方标记 sunset）。ragas 0.4.3 为最新版，该 bug 未修复。

方案：在导入 ragas 之前，向 `sys.modules` 注入一个最小的 shim 模块。
`ChatVertexAI` 仅被 ragas 放入 `MULTIPLE_COMPLETION_SUPPORTED` 列表（懒加载），
在本项目中永远不会被实例化，因此一个占位类即可，无需安装重型 Google 依赖。

用法：任何评估脚本的第一行必须调用 `apply_ragas_compat()`（或在 import ragas 前
import 本模块）。幂等，可重复调用。
"""

from __future__ import annotations

import sys
import types
from importlib import import_module

_PATCHED = False


def apply_ragas_compat() -> None:
    """注入缺失的 langchain_community.chat_models.vertexai shim（幂等）。"""
    global _PATCHED
    if _PATCHED:
        return

    module_path = "langchain_community.chat_models.vertexai"
    if module_path in sys.modules:
        _PATCHED = True
        return

    cm = import_module("langchain_community.chat_models")
    shim = types.ModuleType(module_path)

    class ChatVertexAI:  # 占位类，绝不实例化
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise NotImplementedError("VertexAI backend is disabled by tandem-scholar eval compat layer.")

    shim.ChatVertexAI = ChatVertexAI
    sys.modules[module_path] = shim
    setattr(cm, "vertexai", shim)
    _PATCHED = True
