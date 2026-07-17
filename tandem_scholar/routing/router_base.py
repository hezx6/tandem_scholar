"""
Router base classes — shared by all router implementations.

Separated from routers.py to avoid circular imports with BertRouter.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ModelPair:
    """A (strong, weak) model pair for routing decisions."""

    strong: str
    weak: str


@dataclass
class RouterConfig:
    """Configuration for router initialization."""

    strong_model: str = ""
    weak_model: str = ""
    threshold: float = 0.5
    extra: dict[str, Any] = field(default_factory=dict)


class Router(abc.ABC):
    """Abstract router — inspired by RouteLLM's ``Router`` class.

    Subclasses must implement ``calculate_strong_win_rate(prompt)``,
    which returns a float in [0,1] indicating the likelihood that
    the *strong* model should handle this prompt.
    """

    @abc.abstractmethod
    def calculate_strong_win_rate(self, prompt: str) -> float:
        """Return win-rate of the strong model for this prompt [0, 1]."""
        ...

    def route(self, prompt: str, threshold: float, pair: ModelPair) -> str:
        """Return the model name based on win-rate vs threshold."""
        score = self.calculate_strong_win_rate(prompt)
        return pair.strong if score >= threshold else pair.weak

    def __str__(self) -> str:
        return type(self).__name__
