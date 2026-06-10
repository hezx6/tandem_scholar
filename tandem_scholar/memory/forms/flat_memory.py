"""
flat_memory.py — 向量存储（论文库）

独立的 ChromaDB 向量存储层。提供向量嵌入、存储和语义检索能力。

职责：
  - 论文文本的 chunk 嵌入与存储
  - 向量相似度检索（带 metadata 过滤）
  - 连接管理与统计

不负责：
  - 图谱查询（见 planar_memory.py）
  - 知识抽取（见 dynamics/formation.py）
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer

from tandem_scholar.config import (
    CHROMA_COLLECTION,
    CHROMA_DB_DIR,
    DEVICE,
    EMBEDDING_MODEL_NAME,
    KG_MAX_CHUNKS,
)


class VectorStore:
    """
    ChromaDB 向量存储，用于论文文本的语义检索。

    Usage::

        vs = VectorStore()
        vs.connect()
        results = vs.search("What is LoRA?", top_k=3)
        results = vs.search("LoRA results", top_k=3, where={"paper_id": {"$in": ["paper1"]}})
    """

    def __init__(self) -> None:
        self._client: chromadb.PersistentClient | None = None
        self._collection: chromadb.Collection | None = None
        self._model: SentenceTransformer | None = None
        self._connected = False

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------
    def connect(self) -> str:
        """建立 ChromaDB 连接并加载嵌入模型。幂等。"""
        if self._connected:
            return "VectorStore: already connected."

        self._client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
        self._collection = self._client.get_or_create_collection(
            name=CHROMA_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
        self._model = SentenceTransformer(EMBEDDING_MODEL_NAME, device=DEVICE)
        self._connected = True

        count = self._collection.count()
        return f"VectorStore: connected ({CHROMA_DB_DIR}), {count} chunks indexed."

    @property
    def is_connected(self) -> bool:
        return self._connected and self._collection is not None

    # ------------------------------------------------------------------
    # 向量检索
    # ------------------------------------------------------------------
    def search(
        self,
        query: str,
        top_k: int = 3,
        where: dict | None = None,
    ) -> dict[str, Any]:
        """
        向量语义检索。

        Parameters
        ----------
        query : str
            自然语言查询，自动添加 "passage: " 前缀以匹配 bge 模型。
        top_k : int
            返回的最大 chunk 数（受 KG_MAX_CHUNKS 限制）。
        where : dict | None
            ChromaDB metadata 过滤条件，如 {"paper_id": {"$in": ["p1","p2"]}}。

        Returns
        -------
        dict
            {"chunks": [...], "query": str, "source_papers": [...]}
        """
        if not self.is_connected:
            return {"error": "VectorStore not connected", "chunks": []}
        if not self._model:
            return {"error": "Embedding model not loaded", "chunks": []}

        top_k = min(top_k, KG_MAX_CHUNKS)

        try:
            embeddings = self._model.encode(
                ["passage: " + query],
                batch_size=1,
                normalize_embeddings=True,
            ).tolist()

            kw: dict[str, Any] = {
                "query_embeddings": embeddings,
                "n_results": top_k * 2,  # overfetch for dedup
                "include": ["documents", "metadatas", "distances"],
            }
            if where is not None:
                kw["where"] = where

            results = self._collection.query(**kw)

            if not results["ids"] or not results["ids"][0]:
                hint = "No matching chunks found."
                if where:
                    hint += f" (filter: {where})"
                return {"chunks": [], "hint": hint}

            chunks = []
            for i in range(min(top_k, len(results["ids"][0]))):
                meta = results["metadatas"][0][i] or {}
                chunks.append(
                    {
                        "chunk_id": results["ids"][0][i],
                        "paper_id": meta.get("paper_id", "?"),
                        "text": results["documents"][0][i][:2000],
                        "score": round(1 - results["distances"][0][i], 4),
                    }
                )

            source_papers = list({c["paper_id"] for c in chunks})
            return {"chunks": chunks, "query": query, "source_papers": source_papers}

        except Exception as exc:
            return {"error": str(exc), "chunks": []}

    # ------------------------------------------------------------------
    # 写入与删除
    # ------------------------------------------------------------------
    def add(
        self,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict] | None = None,
    ) -> str:
        """批量添加 chunk 到向量库。"""
        if not self.is_connected:
            return "Error: VectorStore not connected"
        if not self._model:
            return "Error: Embedding model not loaded"

        try:
            embeddings = self._model.encode(
                ["passage: " + d for d in documents],
                batch_size=64,
                normalize_embeddings=True,
            ).tolist()

            self._collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas or [{}] * len(ids),
            )
            return f"VectorStore: added {len(ids)} chunks."
        except Exception as exc:
            return f"VectorStore add error: {exc}"

    def delete(self, ids: list[str]) -> str:
        """按 ID 删除 chunk。"""
        if not self.is_connected:
            return "Error: VectorStore not connected"
        try:
            self._collection.delete(ids=ids)
            return f"VectorStore: deleted {len(ids)} chunks."
        except Exception as exc:
            return f"VectorStore delete error: {exc}"

    # ------------------------------------------------------------------
    # 统计
    # ------------------------------------------------------------------
    @property
    def count(self) -> int:
        """已索引 chunk 总数。"""
        if not self.is_connected:
            return 0
        return self._collection.count()

    def get_stats(self) -> dict[str, Any]:
        """返回向量库统计信息。"""
        if not self.is_connected:
            return {"error": "VectorStore not connected"}
        try:
            return {
                "total_chunks": self._collection.count(),
                "collection": CHROMA_COLLECTION,
                "db_path": str(CHROMA_DB_DIR),
            }
        except Exception as exc:
            return {"error": str(exc)}
