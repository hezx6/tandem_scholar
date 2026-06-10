"""
dynamics/ — 记忆生命周期

formation.py — 知识形成：从论文文本抽取结构化知识
evolution.py — 记忆演化：去重、过期、遗忘
retrieval.py — 混合检索：三层降级 + LLM rerank
"""

from tandem_scholar.memory.dynamics.formation import FormationEngine
from tandem_scholar.memory.dynamics.evolution import EvolutionEngine
from tandem_scholar.memory.dynamics.retrieval import RetrievalEngine

__all__ = ["FormationEngine", "EvolutionEngine", "RetrievalEngine"]
