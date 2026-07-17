"""
tandem_scholar.routing — Unified model gateway inspired by RouteLLM.

Architecture (adapted from https://github.com/lm-sys/RouteLLM)::

    User message
         │
         ▼
    ┌─────────────────────────────────────┐
    │  Controller                          │
    │  • holds multiple Router instances   │
    │  • model="cascade-0.5" → parse &     │
    │    route                             │
    └──────────┬──────────────────────────┘
               │
    ┌──────────┴──────────┐
    ▼                     ▼
┌──────────────┐  ┌──────────────────┐
│ strong_model  │  │  weak_model      │
│ (cloud LLM)   │  │  (local LLM)     │
└──────────────┘  └──────────────────┘
"""

from __future__ import annotations

from .controller import Controller, RouteDecision, RouterStats, RoutingError
from .router_base import ModelPair, Router, RouterConfig
from .routers import (
    ROUTER_CLS,
    BertCascadeRouter,
    CascadeRouter,
    ConfigRouter,
    KeywordRouter,
    LLMJudgeRouter,
    RandomRouter,
)
from .bert_router import BertRouter
from .preference_store import PreferenceStore

__all__ = [
    "Controller",
    "ModelPair",
    "RouteDecision",
    "RouterStats",
    "RoutingError",
    "Router",
    "RouterConfig",
    "KeywordRouter",
    "LLMJudgeRouter",
    "CascadeRouter",
    "BertCascadeRouter",
    "BertRouter",
    "ConfigRouter",
    "RandomRouter",
    "ROUTER_CLS",
    "PreferenceStore",
]
