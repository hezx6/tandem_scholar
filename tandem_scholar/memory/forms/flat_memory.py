"""
flat_memory.py — 向量存储（论文库）+ BM25 混合检索

独立的 ChromaDB 向量存储层 + BM25 关键词检索引擎。
提供向量嵌入、存储、语义检索以及 BM25 混合检索（RRF 融合）。

职责：
  - 论文文本的 chunk 嵌入与存储
  - 向量相似度检索（带 metadata 过滤）
  - BM25 关键词检索 + RRF 混合排序
  - 连接管理与统计

不负责：
  - 图谱查询（见 planar_memory.py）
  - 知识抽取（见 dynamics/formation.py）
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer

from tandem_scholar.config import (
    BM25_ALPHA,
    BM25_B,
    BM25_ENABLED,
    BM25_K1,
    CHROMA_COLLECTION,
    CHROMA_DB_DIR,
    DEVICE,
    EMBEDDING_MODEL_NAME,
    KG_MAX_CHUNKS,
    RRF_CANDIDATE_POOL,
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
        # BM25 相关
        self._bm25: Any = None
        self._bm25_docs: list[str] = []
        self._bm25_ids: list[str] = []
        self._bm25_metadatas: list[dict] = []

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
        # 如果启用 BM25 且有数据，构建 BM25 索引
        if BM25_ENABLED and count > 0:
            self._rebuild_bm25_index()

        bm25_status = "BM25 enabled" if (BM25_ENABLED and self._bm25 is not None) else "BM25 disabled"
        return f"VectorStore: connected ({CHROMA_DB_DIR}), {count} chunks indexed. {bm25_status}."

    @property
    def is_connected(self) -> bool:
        return self._connected and self._collection is not None

    # ------------------------------------------------------------------
    # BM25 索引
    # ------------------------------------------------------------------
    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """将文本分词为 token 列表（小写 + 字母数字 + 最小长度过滤）。"""
        text = text.lower()
        tokens = re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", text)
        return [t for t in tokens if len(t) >= 2]

    def _rebuild_bm25_index(self) -> str:
        """
        从 ChromaDB 全量数据重建 BM25 索引。
        每次 add/delete 后自动调用。
        """
        if not self.is_connected:
            return "BM25: not connected"

        try:
            # 拉取全量数据（分批以防数据量过大）
            all_ids: list[str] = []
            all_docs: list[str] = []
            all_metadatas: list[dict] = []
            offset = 0
            batch = 500
            while True:
                chunk = self._collection.get(
                    offset=offset,
                    limit=batch,
                    include=["documents", "metadatas"],
                )
                if not chunk["ids"]:
                    break
                all_ids.extend(chunk["ids"])
                all_docs.extend(chunk["documents"])
                all_metadatas.extend(chunk["metadatas"] or [{}] * len(chunk["ids"]))
                offset += batch
                if len(chunk["ids"]) < batch:
                    break

            if not all_docs:
                self._bm25 = None
                self._bm25_docs = []
                self._bm25_ids = []
                self._bm25_metadatas = []
                return "BM25: no documents to index"

            from rank_bm25 import BM25Okapi

            tokenized_corpus = [self._tokenize(doc) for doc in all_docs]
            self._bm25 = BM25Okapi(tokenized_corpus, k1=BM25_K1, b=BM25_B)
            self._bm25_docs = all_docs
            self._bm25_ids = all_ids
            self._bm25_metadatas = all_metadatas

            return f"BM25: indexed {len(all_docs)} chunks (k1={BM25_K1}, b={BM25_B})"
        except Exception as exc:
            self._bm25 = None
            return f"BM25 rebuild error: {exc}"

    # ------------------------------------------------------------------
    # 检索（向量 + 可选 BM25 混合）
    # ------------------------------------------------------------------
    def search(
        self,
        query: str,
        top_k: int = 3,
        where: dict | None = None,
        hybrid: bool | None = None,
        alpha: float | None = None,
    ) -> dict[str, Any]:
        """
        混合检索：向量 + BM25（通过 RRF 或加权融合）。

        Parameters
        ----------
        query : str
            自然语言查询。
        top_k : int
            返回的最大 chunk 数（受 KG_MAX_CHUNKS 限制）。
        where : dict | None
            ChromaDB metadata 过滤条件。
        hybrid : bool | None
            是否启用混合检索。None=使用配置默认值。
        alpha : float | None
            BM25 权重 (0=纯向量, 1=纯BM25)。None=使用配置默认值。

        Returns
        -------
        dict
            {"chunks": [...], "query": str, "source_papers": [...], "method": str}
        """
        if not self.is_connected:
            return {"error": "VectorStore not connected", "chunks": []}
        if not self._model:
            return {"error": "Embedding model not loaded", "chunks": []}

        top_k = min(top_k, KG_MAX_CHUNKS)
        use_hybrid = BM25_ENABLED if hybrid is None else hybrid
        use_alpha = BM25_ALPHA if alpha is None else alpha

        # ── 纯向量检索 ──
        if not use_hybrid or self._bm25 is None:
            return self._vector_search_only(query, top_k, where)

        # ── 混合检索：向量 + BM25 → RRF 融合 ──
        try:
            vec_results = self._vector_search_raw(query, RRF_CANDIDATE_POOL, where)
            bm25_results = self._bm25_search_raw(query, RRF_CANDIDATE_POOL, where)

            # RRF 融合
            merged = self._rrf_fuse(vec_results, bm25_results, top_k, use_alpha)

            source_papers = list({c["paper_id"] for c in merged})
            return {
                "chunks": merged,
                "query": query,
                "source_papers": source_papers,
                "method": f"hybrid(α={use_alpha:.2f})",
            }
        except Exception as exc:
            # 降级到纯向量
            return self._vector_search_only(query, top_k, where)

    # ------------------------------------------------------------------
    # 内部：纯向量检索（原 search 逻辑）
    # ------------------------------------------------------------------
    def _vector_search_only(self, query: str, top_k: int, where: dict | None) -> dict[str, Any]:
        """纯向量语义检索，返回与 search() 一致的格式。"""
        try:
            embeddings = self._model.encode(
                ["passage: " + query],
                batch_size=1,
                normalize_embeddings=True,
            ).tolist()

            kw: dict[str, Any] = {
                "query_embeddings": embeddings,
                "n_results": top_k * 2,
                "include": ["documents", "metadatas", "distances"],
            }
            if where is not None:
                kw["where"] = where

            results = self._collection.query(**kw)

            if not results["ids"] or not results["ids"][0]:
                hint = "No matching chunks found."
                if where:
                    hint += f" (filter: {where})"
                return {"chunks": [], "hint": hint, "method": "vector_only"}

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
            return {"chunks": chunks, "query": query, "source_papers": source_papers, "method": "vector_only"}
        except Exception as exc:
            return {"error": str(exc), "chunks": [], "method": "vector_only"}

    # ------------------------------------------------------------------
    # 内部：原始向量结果（不做 top_k 截断，用于 RRF）
    # ------------------------------------------------------------------
    def _vector_search_raw(self, query: str, top_k: int, where: dict | None) -> list[dict]:
        """返回原始向量搜索结果列表，不截断。"""
        embeddings = self._model.encode(
            ["passage: " + query],
            batch_size=1,
            normalize_embeddings=True,
        ).tolist()

        kw: dict[str, Any] = {
            "query_embeddings": embeddings,
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where is not None:
            kw["where"] = where

        results = self._collection.query(**kw)
        items = []
        if results["ids"] and results["ids"][0]:
            for i in range(len(results["ids"][0])):
                meta = results["metadatas"][0][i] or {}
                items.append(
                    {
                        "chunk_id": results["ids"][0][i],
                        "paper_id": meta.get("paper_id", "?"),
                        "text": results["documents"][0][i],
                        "score": round(1 - results["distances"][0][i], 4),
                        "rank": i,
                    }
                )
        return items

    # ------------------------------------------------------------------
    # 内部：BM25 原始结果
    # ------------------------------------------------------------------
    def _bm25_search_raw(self, query: str, top_k: int, where: dict | None) -> list[dict]:
        """返回原始 BM25 搜索结果列表。"""
        if self._bm25 is None:
            return []

        tokenized_query = self._tokenize(query)
        if not tokenized_query:
            return []

        scores = self._bm25.get_scores(tokenized_query)
        # 按 BM25 score 降序排列
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)

        items = []
        for orig_idx, score in ranked[:top_k]:
            doc_id = self._bm25_ids[orig_idx]
            meta = self._bm25_metadatas[orig_idx]

            # 如果 where 过滤存在，跳过不匹配的
            if where is not None:
                if not self._match_where(meta, where):
                    continue

            items.append(
                {
                    "chunk_id": doc_id,
                    "paper_id": meta.get("paper_id", "?"),
                    "text": self._bm25_docs[orig_idx],
                    "score": round(float(score), 4),
                    "rank": len(items),
                }
            )
        return items

    # ------------------------------------------------------------------
    # 内部：RRF 融合（分数归一化 + RRF bonus）
    # ------------------------------------------------------------------
    def _rrf_fuse(
        self,
        vec_items: list[dict],
        bm25_items: list[dict],
        top_k: int,
        alpha: float,
    ) -> list[dict]:
        """
        RRF（Reciprocal Rank Fusion）+ 加权融合。

        对每个文档，计算:
          score = α · BM25_norm + (1-α) · vec_norm + 0.1 · rrf_sum

        实验结论（2026-08-13）：曾改为纯加权 RRF（只对排名操作），但在本数据集上
        整体 MRR 不升反降（负收益题 q13/q40 的根源是向量对相关 chunk 无召回，
        而非融合公式）。故恢复此「分数归一化 + RRF bonus」方案，保留更大的候选池。
        """
        fused: dict[str, dict] = {}
        k = 60  # RRF 常数

        for item in vec_items:
            cid = item["chunk_id"]
            fused[cid] = {
                "chunk_id": cid,
                "paper_id": item["paper_id"],
                "text": item["text"],
                "score": 0.0,
                "vec_score": item["score"],
                "bm25_score": 0.0,
                "rrf_vec": 1.0 / (item["rank"] + k),
                "rrf_bm25": 0.0,
            }

        for item in bm25_items:
            cid = item["chunk_id"]
            rrf_bm25 = 1.0 / (item["rank"] + k)
            if cid in fused:
                fused[cid]["bm25_score"] = item["score"]
                fused[cid]["rrf_bm25"] = rrf_bm25
            else:
                fused[cid] = {
                    "chunk_id": cid,
                    "paper_id": item["paper_id"],
                    "text": item["text"],
                    "score": 0.0,
                    "vec_score": 0.0,
                    "bm25_score": item["score"],
                    "rrf_vec": 0.0,
                    "rrf_bm25": rrf_bm25,
                }

        # 融合打分: alpha * BM25_score (归一化) + (1-alpha) * vec_score + 0.1 * RRF
        max_vec = max((v["vec_score"] for v in fused.values()), default=1.0)
        max_bm25 = max((v["bm25_score"] for v in fused.values()), default=1.0)
        max_vec = max(max_vec, 1e-6)
        max_bm25 = max(max_bm25, 1e-6)

        for cid, v in fused.items():
            norm_vec = v["vec_score"] / max_vec
            norm_bm25 = v["bm25_score"] / max_bm25
            rrf_sum = v["rrf_vec"] + v["rrf_bm25"]
            # 综合分数 = α × BM25 + (1-α) × 向量 + 0.1 × RRF (辅助排序)
            v["score"] = round(alpha * norm_bm25 + (1 - alpha) * norm_vec + 0.1 * rrf_sum, 4)

        # 按融合分数降序排列
        sorted_items = sorted(fused.values(), key=lambda x: x["score"], reverse=True)

        # 截断并简化输出
        result = []
        for item in sorted_items[:top_k]:
            result.append(
                {
                    "chunk_id": item["chunk_id"],
                    "paper_id": item["paper_id"],
                    "text": item["text"][:2000],
                    "score": item["score"],
                }
            )
        return result

    # ------------------------------------------------------------------
    # 内部：简易 where 匹配（用于 BM25 过滤）
    # ------------------------------------------------------------------
    @staticmethod
    def _match_where(meta: dict, where: dict) -> bool:
        """简易 ChromaDB where 条件匹配（仅支持 $in 操作符）。"""
        for key, condition in where.items():
            if isinstance(condition, dict) and "$in" in condition:
                if meta.get(key) not in condition["$in"]:
                    return False
            elif isinstance(condition, str):
                if meta.get(key) != condition:
                    return False
        return True

    # ------------------------------------------------------------------
    # 写入与删除
    # ------------------------------------------------------------------
    def add(
        self,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict] | None = None,
    ) -> str:
        """批量添加 chunk 到向量库，增量追加 BM25 索引。"""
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

            # BM25 增量追加
            if BM25_ENABLED:
                from rank_bm25 import BM25Okapi

                self._bm25_docs.extend(documents)
                self._bm25_ids.extend(ids)
                self._bm25_metadatas.extend(metadatas or [{}] * len(ids))
                # 重建全部（rank_bm25 不支持增量，但数据量不大时足够快）
                self._rebuild_bm25_index()

            return f"VectorStore: added {len(ids)} chunks."
        except Exception as exc:
            return f"VectorStore add error: {exc}"

    def delete(self, ids: list[str]) -> str:
        """按 ID 删除 chunk，并重建 BM25 索引。"""
        if not self.is_connected:
            return "Error: VectorStore not connected"
        try:
            self._collection.delete(ids=ids)
            if BM25_ENABLED:
                self._rebuild_bm25_index()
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
        """返回向量库统计信息（含 BM25 状态）。"""
        if not self.is_connected:
            return {"error": "VectorStore not connected"}
        try:
            return {
                "total_chunks": self._collection.count(),
                "collection": CHROMA_COLLECTION,
                "db_path": str(CHROMA_DB_DIR),
                "bm25_enabled": BM25_ENABLED,
                "bm25_ready": self._bm25 is not None,
                "bm25_alpha": BM25_ALPHA,
            }
        except Exception as exc:
            return {"error": str(exc)}
