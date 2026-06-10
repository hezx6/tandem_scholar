"""
Tandem Scholar Memory System
=============================
三层记忆架构：forms（记忆形式）→ functions（记忆功能）→ dynamics（记忆生命周期）

forms/   — 记忆的物理存储形式：向量、图谱、分层摘要
functions/ — 记忆的功能接口：事实、经验、工作记忆
dynamics/  — 记忆的生命周期：形成、演化、检索
"""

from tandem_scholar.memory.forms.flat_memory import VectorStore
from tandem_scholar.memory.forms.planar_memory import GraphStore, CitationGraph
from tandem_scholar.memory.forms.hierarchical import HierarchicalSummary
from tandem_scholar.memory.functions.factual import FactualMemory
from tandem_scholar.memory.functions.experiential import ExperientialMemory
from tandem_scholar.memory.functions.working import WorkingMemory
from tandem_scholar.memory.functions.manuscript_memory import ManuscriptMemory
from tandem_scholar.memory.dynamics.formation import FormationEngine
from tandem_scholar.memory.dynamics.evolution import EvolutionEngine
from tandem_scholar.memory.dynamics.retrieval import RetrievalEngine

__all__ = [
    # forms
    "VectorStore",
    "GraphStore",
    "CitationGraph",
    "HierarchicalSummary",
    # functions
    "FactualMemory",
    "ExperientialMemory",
    "WorkingMemory",
    "ManuscriptMemory",
    # dynamics
    "FormationEngine",
    "EvolutionEngine",
    "RetrievalEngine",
]
