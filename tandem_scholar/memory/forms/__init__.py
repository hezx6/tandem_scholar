"""
forms/ — 记忆的物理存储形式

flat_memory:   向量存储（论文库），基于 ChromaDB
planar_memory: 图谱存储（引用图 + 实体关系），基于 Neo4j
hierarchical:  分层摘要（论文 → 章节 → 要点），基于 LLM
"""

from tandem_scholar.memory.forms.flat_memory import VectorStore
from tandem_scholar.memory.forms.planar_memory import GraphStore
from tandem_scholar.memory.forms.hierarchical import HierarchicalSummary

__all__ = ["VectorStore", "GraphStore", "HierarchicalSummary"]
