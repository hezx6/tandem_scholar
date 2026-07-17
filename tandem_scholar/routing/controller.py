"""
Controller — unified model gateway adapted from RouteLLM.

RouteLLM design (lm-sys/RouteLLM):
    - ``Controller`` holds multiple router instances
    - Model name format: ``router-{name}-{threshold}`` (e.g. ``router-mf-0.1159``)
    - ``completion()`` / ``acompletion()`` match OpenAI's Chat Completions API
    - Uses LiteLLM for provider-agnostic calls

tandem-scholar adaptation:
    - Uses OpenAI SDK directly (cloud + local, both OpenAI-compatible)
    - Adds ``route_decision()`` returning a ``RouteDecision`` for downstream use
    - Integrates with tandem-scholar's streaming infrastructure
    - Replaces LiteLLM with existing OpenAI clients
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Optional

from openai import AsyncOpenAI, OpenAI

from tandem_scholar.config import (
    CLOUD_API_KEY,
    CLOUD_BASE_URL,
    CLOUD_MODEL,
    LOCAL_API_KEY,
    LOCAL_BASE_URL,
    LOCAL_MODEL,
    LOCAL_TEMPERATURE,
    LOCAL_TOP_K,
    LOCAL_TOP_P,
    LOGS_DIR,
)

from .router_base import ModelPair, Router, RouterConfig
from .routers import ROUTER_CLS, _get_router_cls
from .preference_store import PreferenceStore


class RoutingError(Exception):
    """Raised when routing configuration is invalid."""


# ---------------------------------------------------------------------------
# Routing result (extended RouteDecision)
# ---------------------------------------------------------------------------
@dataclass
class RouteDecision:
    """Result of a routing decision — tandem-scholar specific."""

    provider: str  # "local" | "cloud"
    model: str  # actual model name (e.g. local model id or cloud model id)
    tools_needed: bool = True
    selected_tool: str = ""
    confidence: float = 0.5
    reason: str = ""
    router_name: str = ""  # which router made the decision
    threshold: float = 0.5  # threshold used


@dataclass
class RouterStats:
    """Usage statistics for UI display."""

    local_calls: int = 0
    cloud_calls: int = 0
    local_errors: int = 0
    cloud_errors: int = 0
    last_provider: str = ""
    last_model: str = ""
    decisions: list[RouteDecision] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Controller — main routing engine
# ---------------------------------------------------------------------------
class Controller:
    """Unified model gateway — RouteLLM-style Controller for tandem-scholar.

    Usage::

        ctrl = Controller(routers=["cascade"])
        decision = ctrl.route_decision("帮我写一段摘要")
        # decision.provider → "cloud", decision.model → "deepseek-chat"

        # Or use the OpenAI-compatible interface:
        response = ctrl.completion(
            model="router-cascade-0.5",
            messages=[{"role": "user", "content": "hello"}],
        )
    """

    def __init__(
        self,
        routers: Optional[list[str]] = None,
        strong_model: Optional[str] = None,
        weak_model: Optional[str] = None,
        config: Optional[dict[str, dict[str, Any]]] = None,
    ) -> None:
        self._routers: dict[str, Router] = {}
        self._model_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.stats = RouterStats()
        self._preference_store: PreferenceStore | None = None  # Phase 2 偏好收集

        # Model pair
        self._strong_model = strong_model or CLOUD_MODEL or ""
        self._weak_model = weak_model or LOCAL_MODEL or ""
        self._model_pair = ModelPair(strong=self._strong_model, weak=self._weak_model)

        # Initialize clients
        self._cloud_client: OpenAI | None = None
        self._async_cloud_client: AsyncOpenAI | None = None
        if CLOUD_API_KEY:
            self._cloud_client = OpenAI(base_url=CLOUD_BASE_URL, api_key=CLOUD_API_KEY)
            self._async_cloud_client = AsyncOpenAI(base_url=CLOUD_BASE_URL, api_key=CLOUD_API_KEY)

        self._local_client: OpenAI | None = None
        self._async_local_client: AsyncOpenAI | None = None
        if LOCAL_BASE_URL:
            try:
                self._local_client = OpenAI(base_url=LOCAL_BASE_URL, api_key=LOCAL_API_KEY or "sk-placeholder")
                self._async_local_client = AsyncOpenAI(base_url=LOCAL_BASE_URL, api_key=LOCAL_API_KEY or "sk-placeholder")
            except Exception:
                pass

        # Default router config
        if config is None:
            config = {
                "cascade": {},
                "keyword": {},
                "llm_judge": {},
                "config": {},
                "random": {},
            }

        # Load routers
        for name in routers or ["cascade"]:
            router_config = config.get(name, {})
            try:
                cls = _get_router_cls(name)
            except KeyError as e:
                raise RoutingError(str(e)) from e
            self._routers[name] = cls(**router_config)

    # -- Properties ---------------------------------------------------------

    @property
    def available_routers(self) -> list[str]:
        return list(self._routers.keys())

    @property
    def model_pair(self) -> ModelPair:
        return self._model_pair

    @property
    def model_counts(self) -> dict[str, dict[str, int]]:
        return dict(self._model_counts)

    @property
    def available(self) -> dict[str, bool]:
        return {
            "cloud": self._cloud_client is not None,
            "local": self._local_client is not None,
        }

    # -- Preference Store (Phase 2) ---------------------------------------

    def enable_preference_collection(self, store: PreferenceStore | None = None) -> None:
        """启用偏好数据收集。

        Args:
            store: 偏好存储器实例，为 None 则使用默认路径。
        """
        if store is None:
            store = PreferenceStore()
        self._preference_store = store

    @property
    def preference_store(self) -> PreferenceStore | None:
        return self._preference_store

    # -- RouteLLM-style model name parsing ---------------------------------

    @staticmethod
    def parse_model_name(model: str) -> tuple[str, float]:
        """Parse ``router-{name}-{threshold}`` → (router_name, threshold).

        Raises ``RoutingError`` if the format is invalid.
        """
        if not model.startswith("router-"):
            raise RoutingError(f"Invalid model '{model}'. Must start with 'router-'. " "Format: router-{router_name}-{threshold}")
        parts = model.split("-", 2)
        if len(parts) < 3:
            raise RoutingError(f"Invalid model '{model}'. Format: router-{name}-{threshold}")
        try:
            threshold = float(parts[2])
        except ValueError as e:
            raise RoutingError(f"Threshold '{parts[2]}' must be a float.") from e
        if not 0 <= threshold <= 1:
            raise RoutingError(f"Threshold {threshold} must be in [0, 1].")
        return parts[1], threshold

    # -- Core routing -------------------------------------------------------

    def route(
        self,
        prompt: str,
        router_name: str,
        threshold: float,
    ) -> str:
        """Return the selected model name (strong or weak)."""
        if router_name not in self._routers:
            raise RoutingError(f"Unknown router '{router_name}'. Available: {list(self._routers.keys())}")
        selected = self._routers[router_name].route(prompt, threshold, self._model_pair)
        self._model_counts[router_name][selected] += 1
        return selected

    def route_decision(
        self,
        message: str,
        tool_names: Optional[list[str]] = None,
        *,
        router_name: str = "",
        threshold: float = 0.5,
    ) -> RouteDecision:
        """Full routing decision including provider, model, and metadata.

        This is the primary API for tandem-scholar's agent loop.
        """
        rname = router_name or "cascade"
        thresh = threshold

        # --- Step 1: try keyword fast-path if using cascade ---
        if rname == "cascade":
            from .routers import _CLOUD_TOOLS, _LOCAL_TOOLS, _INTENT_TO_TOOL_MAP

            # Match longest keywords first (e.g. "搜索论文" before "搜索")
            sorted_keywords = sorted(_INTENT_TO_TOOL_MAP.items(), key=lambda x: len(x[0]), reverse=True)
            for keyword, inferred_tool in sorted_keywords:
                if keyword in message:
                    if inferred_tool in _LOCAL_TOOLS:
                        dec = RouteDecision(
                            provider="local",
                            model=self._weak_model,
                            tools_needed=True,
                            selected_tool=inferred_tool,
                            confidence=0.85,
                            reason=f"keyword '{keyword}' → local tool '{inferred_tool}'",
                            router_name=rname,
                            threshold=thresh,
                        )
                        self._record_decision(dec)
                        return dec
                    elif inferred_tool in _CLOUD_TOOLS:
                        dec = RouteDecision(
                            provider="cloud",
                            model=self._strong_model,
                            tools_needed=True,
                            selected_tool=inferred_tool,
                            confidence=0.85,
                            reason=f"keyword '{keyword}' → cloud tool '{inferred_tool}'",
                            router_name=rname,
                            threshold=thresh,
                        )
                        self._record_decision(dec)
                        return dec

        # --- Step 2: use Router's win-rate mechanism ---
        try:
            selected_model = self.route(message, rname, thresh)
        except RoutingError:
            # Fallback: cloud
            dec = RouteDecision(
                provider="cloud",
                model=self._strong_model,
                confidence=0.5,
                reason=f"router '{rname}' unavailable, fallback to cloud",
                router_name=rname,
                threshold=thresh,
            )
            self._record_decision(dec)
            return dec

        is_cloud = selected_model == self._strong_model
        dec = RouteDecision(
            provider="cloud" if is_cloud else "local",
            model=selected_model,
            confidence=thresh if is_cloud else 1.0 - thresh,
            reason=f"router '{rname}' (threshold={thresh}) → {'cloud' if is_cloud else 'local'}",
            router_name=rname,
            threshold=thresh,
        )
        self._record_decision(dec)
        return dec

    def _record_decision(self, dec: RouteDecision) -> None:
        """Update stats with the latest decision."""
        if dec.provider == "cloud":
            self.stats.cloud_calls += 1
        else:
            self.stats.local_calls += 1
        self.stats.last_provider = dec.provider
        self.stats.last_model = dec.model
        self.stats.decisions.append(dec)
        # Keep last 100 decisions in memory
        if len(self.stats.decisions) > 100:
            self.stats.decisions = self.stats.decisions[-100:]

    def report_error(self, provider: str) -> None:
        """Mark an error for the given provider."""
        if provider == "cloud":
            self.stats.cloud_errors += 1
        else:
            self.stats.local_errors += 1

    def record_outcome(
        self,
        prompt: str,
        routed_provider: str,
        was_accepted: bool = True,
        was_regenerated: bool = False,
        regenerated_provider: str = "",
    ) -> None:
        """记录路由结果（Phase 2 偏好数据收集）。

        应在用户交互完成后调用，用于积累训练数据。

        Args:
            prompt: 用户原始消息
            routed_provider: 路由决策的 provider ("cloud" | "local")
            was_accepted: 用户是否接受了该回复
            was_regenerated: 用户是否重新生成了回复
            regenerated_provider: 如果重新生成，使用了哪个 provider
        """
        if self._preference_store is not None:
            self._preference_store.record_decision_outcome(
                prompt=prompt,
                routed_provider=routed_provider,
                was_accepted=was_accepted,
                was_regenerated=was_regenerated,
                regenerated_provider=regenerated_provider,
            )

    # -- Client access ------------------------------------------------------

    def get_client(self, provider: str) -> tuple[OpenAI | AsyncOpenAI | None, str]:
        """Return (client, model_name) for the given provider.

        Provider can be "cloud" or "local".
        """
        if provider == "cloud":
            return self._cloud_client, self._strong_model
        return self._local_client, self._weak_model

    def get_async_client(self, provider: str) -> tuple[AsyncOpenAI | None, str]:
        """Return (async_client, model_name) for the given provider."""
        if provider == "cloud":
            return self._async_cloud_client, self._strong_model
        return self._async_local_client, self._weak_model

    # -- OpenAI-compatible interface (RouteLLM pattern) ---------------------

    def _get_routed_model_for_completion(self, messages: list[dict], router: str, threshold: float) -> str:
        prompt = messages[-1]["content"] if messages else ""
        return self.route(prompt, router, threshold)

    def completion(
        self,
        *,
        router: Optional[str] = None,
        threshold: Optional[float] = None,
        **kwargs: Any,
    ) -> Any:
        """OpenAI-compatible sync completion.

        Model name can be ``router-{name}-{threshold}``, or specify
        ``router`` and ``threshold`` directly.
        """
        if "model" in kwargs:
            router, threshold = self.parse_model_name(kwargs["model"])

        if router is None or threshold is None:
            raise RoutingError("Router or threshold unspecified.")

        kwargs["model"] = self._get_routed_model_for_completion(kwargs.get("messages", []), router, threshold)
        return self._cloud_client.chat.completions.create(**kwargs)  # type: ignore

    async def acompletion(
        self,
        *,
        router: Optional[str] = None,
        threshold: Optional[float] = None,
        **kwargs: Any,
    ) -> Any:
        """OpenAI-compatible async completion."""
        if "model" in kwargs:
            router, threshold = self.parse_model_name(kwargs["model"])

        if router is None or threshold is None:
            raise RoutingError("Router or threshold unspecified.")

        kwargs["model"] = self._get_routed_model_for_completion(kwargs.get("messages", []), router, threshold)
        return await self._async_cloud_client.chat.completions.create(**kwargs)  # type: ignore
