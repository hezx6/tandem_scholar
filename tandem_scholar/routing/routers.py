"""
Routers — abstract base + concrete implementations.

Adapted from RouteLLM (lm-sys/RouteLLM) with tandem-scholar specific routers.

RouteLLM design pattern:
    Each router implements ``calculate_strong_win_rate(prompt) → float [0,1]``.
    The ``route()`` method compares this score to a threshold:
        score ≥ threshold → strong model (cloud)
        score < threshold → weak model (local)

tandem-scholar routers:
    - ``KeywordRouter``    — fast-path keyword matching (original logic)
    - ``LLMJudgeRouter``   — local model judges complexity (original logic)
    - ``CascadeRouter``    — KeywordRouter first, fallback to LLMJudgeRouter
    - ``ConfigRouter``     — rule-based routing by tool name
    - ``RandomRouter``     — random routing (from RouteLLM)
"""

from __future__ import annotations

import json
import random
import re
from typing import Any

from openai import OpenAI

from tandem_scholar.config import (
    CLOUD_MODEL,
    LOCAL_API_KEY,
    LOCAL_BASE_URL,
    LOCAL_MODEL,
    LOCAL_TEMPERATURE,
    LOCAL_TOP_K,
    LOCAL_TOP_P,
)
from tandem_scholar.routing.router_base import ModelPair, Router, RouterConfig

# ---------------------------------------------------------------------------
# KeywordRouter — fast-path keyword matching  (原 tandem-scholar 关键词逻辑)
# ---------------------------------------------------------------------------
_LOCAL_TOOLS = {
    "read_file",
    "grep_search",
    "file_search",
    "glob",
    "list_teammates",
    "task_list",
    "task_get",
    "check_inbox",
    "list_crons",
    "check_background",
    "memory_read",
}

_CLOUD_TOOLS = {
    "task",
    "task_create",
    "search_papers",
    "compile_latex",
    "spawn_teammate",
    "broadcast",
}

_INTENT_TO_TOOL_MAP: dict[str, str] = {
    "读": "read_file",
    "查看": "read_file",
    "打开": "read_file",
    "显示": "read_file",
    "摘要": "read_file",
    "搜索": "grep_search",
    "找": "grep_search",
    "查找": "grep_search",
    "写": "write_file",
    "修改": "edit_file",
    "搜索论文": "search_papers",
    "调研": "search_papers",
}


class KeywordRouter(Router):
    """Route by matching Chinese intent keywords.

    - If a keyword maps to a ``_LOCAL_TOOLS`` tool → strong win-rate = 0.0 (local)
    - If it maps to a ``_CLOUD_TOOLS`` tool   → strong win-rate = 1.0 (cloud)
    - No match                                → strong win-rate = 0.5 (uncertain)

    Keywords are matched longest-first to avoid short substrings (e.g. ``搜索``)
    shadowing longer phrases (e.g. ``搜索论文``).
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__()
        # Sort by length descending so "搜索论文" matches before "搜索"
        self._intent_map = dict(
            sorted(
                _INTENT_TO_TOOL_MAP.items(),
                key=lambda x: len(x[0]),
                reverse=True,
            )
        )

    def calculate_strong_win_rate(self, prompt: str) -> float:
        for keyword, tool in self._intent_map.items():
            if keyword in prompt:
                if tool in _LOCAL_TOOLS:
                    return 0.0  # → weak model (local)
                elif tool in _CLOUD_TOOLS:
                    return 1.0  # → strong model (cloud)
        return 0.5  # uncertain → let downstream judge


# ---------------------------------------------------------------------------
# LLMJudgeRouter — ask the local model to judge  (原 LLM Judge 逻辑)
# ---------------------------------------------------------------------------
class LLMJudgeRouter(Router):
    """Use a local LLM to decide routing.

    The local model receives the user message plus a system prompt and
    returns a JSON with ``confidence`` [0,1] — mapped to strong win-rate.
    """

    ROUTER_SYSTEM_PROMPT = """You are a routing judge for an AI academic writing agent.
Your job is to decide whether this request needs a powerful cloud model.

- **local** — for simple reads, grep, editing existing content, basic Q&A
- **cloud** — for complex reasoning, writing new sections, language analysis, research

Output ONLY a JSON object with keys:
{"model": "local|cloud", "confidence": 0.0-1.0, "reason": "short reason"}"""

    def __init__(
        self,
        base_url: str = "",
        model: str = "",
        api_key: str = "",
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.base_url = base_url or LOCAL_BASE_URL
        self.model = model or LOCAL_MODEL
        self.api_key = api_key or LOCAL_API_KEY
        self._client: OpenAI | None = None
        if self.base_url:
            try:
                self._client = OpenAI(
                    base_url=self.base_url,
                    api_key=self.api_key or "sk-placeholder",
                )
            except Exception:
                pass

    @property
    def available(self) -> bool:
        return self._client is not None

    def calculate_strong_win_rate(self, prompt: str) -> float:
        """Ask the local model for a confidence score → map to win-rate."""
        if not self._client:
            return 0.5  # no local judge → uncertain

        examples = (
            "Examples:\n" '- "帮我总结一下这篇论文" -> {"model": "local", "confidence": 0.9, "reason": "simple read task"}\n' '- "对比这两篇论文的创新点" -> {"model": "cloud", "confidence": 0.9, "reason": "complex reasoning"}\n'
        )

        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.ROUTER_SYSTEM_PROMPT},
                    {"role": "user", "content": f"{examples}\nMessage: {prompt}\n\nRespond with JSON."},
                ],
                temperature=1.0,
                top_p=0.95,
                extra_body={"top_k": 64},
                response_format={"type": "json_object"},
            )
            raw = resp.choices[0].message.content or "{}"
        except Exception:
            return 0.5  # error → uncertain, let threshold decide

        # Extract JSON from response
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            return 0.5
        try:
            data = json.loads(match.group())
        except json.JSONDecodeError:
            return 0.5

        provider = data.get("model", "local")
        confidence = float(data.get("confidence", 0.5))

        # provider=cloud → high win-rate for strong model
        if provider == "cloud":
            # Use confidence directly, but ensure it's meaningful
            return max(confidence, 0.6)
        else:
            # provider=local → low win-rate for strong model
            return 1.0 - max(confidence, 0.6)


# ---------------------------------------------------------------------------
# CascadeRouter — KeywordRouter first, fallback to LLMJudgeRouter
# ---------------------------------------------------------------------------
class CascadeRouter(Router):
    """Combined router: keyword fast-path → LLM judge fallback.

    This is the recommended default router for tandem-scholar.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__()
        self._keyword = KeywordRouter(**kwargs)
        self._llm_judge = LLMJudgeRouter(**kwargs)

    @property
    def available(self) -> bool:
        return self._keyword is not None

    def calculate_strong_win_rate(self, prompt: str) -> float:
        # Step 1: keyword match
        kw_score = self._keyword.calculate_strong_win_rate(prompt)
        if kw_score == 0.0 or kw_score == 1.0:
            return kw_score  # decisive keyword match

        # Step 2: LLM judge fallback
        return self._llm_judge.calculate_strong_win_rate(prompt)


# ---------------------------------------------------------------------------
# ConfigRouter — rule-based routing by tool name  (RouteLLM-style config)
# ---------------------------------------------------------------------------
class ConfigRouter(Router):
    """Route based on tool-name match (synchronous, zero-cost).

    If the prompt explicitly mentions a tool name, route accordingly.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__()

    def calculate_strong_win_rate(self, prompt: str) -> float:
        prompt_lower = prompt.lower()
        # Cloud tools mentioned → strong model
        for tool in _CLOUD_TOOLS:
            if tool.lower() in prompt_lower:
                return 1.0
        # Local tools mentioned → weak model
        for tool in _LOCAL_TOOLS:
            if tool.lower() in prompt_lower:
                return 0.0
        return 0.5


# ---------------------------------------------------------------------------
# BertCascadeRouter — Keyword → BERT → LLM Judge 三级级联（Phase 2 推荐）
# ---------------------------------------------------------------------------
class BertCascadeRouter(Router):
    """三级级联路由器：关键词快路径 → BERT 专用模型 → LLM Judge 兜底。

    Phase 2 推荐默认路由器，比 CascadeRouter 多了一层轻量 BERT 判断。
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__()
        from tandem_scholar.routing.bert_router import BertRouter  # 延迟导入避免循环

        self._keyword = KeywordRouter(**kwargs)
        self._bert = BertRouter(**kwargs)
        self._llm_judge = LLMJudgeRouter(**kwargs)

    @property
    def available(self) -> bool:
        return True  # keyword always available

    def calculate_strong_win_rate(self, prompt: str) -> float:
        # Step 1: 关键词快路径（确定性强）
        kw_score = self._keyword.calculate_strong_win_rate(prompt)
        if kw_score == 0.0 or kw_score == 1.0:
            return kw_score

        # Step 2: BERT 专用路由模型（快速、低成本）
        if self._bert.available:
            bert_score = self._bert.calculate_strong_win_rate(prompt)
            # BERT 足够确信时直接返回（避免走 LLM）
            if bert_score >= 0.8 or bert_score <= 0.2:
                return bert_score
            # BERT 不确定时取加权平均作为参考，继续走 LLM
            # 但为了降低延迟，如果 BERT 有一定倾向(>0.65/<0.35)也直接采用
            if bert_score >= 0.65 or bert_score <= 0.35:
                return bert_score

        # Step 3: LLM Judge 兜底（最慢但最准确）
        return self._llm_judge.calculate_strong_win_rate(prompt)


# ---------------------------------------------------------------------------
# RandomRouter (from RouteLLM)
# ---------------------------------------------------------------------------
class RandomRouter(Router):
    """Randomly route — useful as a baseline / A/B testing."""

    def calculate_strong_win_rate(self, prompt: str) -> float:
        return random.uniform(0, 1)


# ---------------------------------------------------------------------------
# Router registry  (RouteLLM pattern — extensible)
# ---------------------------------------------------------------------------
ROUTER_CLS: dict[str, type[Router]] = {
    "cascade": CascadeRouter,
    "bert_cascade": BertCascadeRouter,
    "keyword": KeywordRouter,
    "llm_judge": LLMJudgeRouter,
    "config": ConfigRouter,
    "random": RandomRouter,
}


def _get_router_cls(name: str) -> type[Router]:
    """Resolve router class by name (with lazy BertRouter/EmbeddingRouter import)."""
    if name == "bert":
        from tandem_scholar.routing.bert_router import BertRouter

        return BertRouter
    if name == "embedding":
        from tandem_scholar.routing.bert_router import EmbeddingRouter

        return EmbeddingRouter
    cls = ROUTER_CLS.get(name)
    if cls is None:
        raise KeyError(f"Unknown router: {name}. Available: {list(ROUTER_CLS.keys()) + ['bert', 'embedding']}")
    return cls
