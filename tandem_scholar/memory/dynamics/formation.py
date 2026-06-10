"""
formation.py — 知识形成（从论文提取知识）

将 paper_kg/build_kg_vec_offline.py 的核心逻辑封装为可调用模块，
支持增量添加单篇论文。

核心流程：
  1. 读取论文 Markdown（MinerU 解析后）
  2. 文本清理 + 切分 Chunk
  3. 写入 VectorStore（向量嵌入）
  4. LLM 抽取实体和关系
  5. 写入 GraphStore（Neo4j 图谱）
  6. 可选：生成 HierarchicalSummary

Usage::

    fm = FormationEngine()
    fm.add_paper("paper_kg/paper_md/2023__Agrawal/SARATHI.md")
    fm.add_paper_batch(["paper1.md", "paper2.md"])
"""

from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import Any

from tandem_scholar.config import KG_MAX_CHUNKS, MEMORY_DIR, WORKDIR


class FormationEngine:
    """
    知识形成引擎：从论文文本中抽取结构化知识并写入记忆系统。

    封装了原 build_kg_vec_offline.py 的核心逻辑。
    """

    def __init__(
        self,
        llm_client=None,
        llm_model: str = "",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        kg_extract_max_chars: int = 3000,
    ) -> None:
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._kg_extract_max_chars = kg_extract_max_chars
        self._llm_client = llm_client
        self._llm_model = llm_model

        # 状态追踪
        self._processed_ids: set[str] = set()

    # ------------------------------------------------------------------
    # LLM client (lazy init)
    # ------------------------------------------------------------------
    def _get_llm(self):
        if self._llm_client is not None:
            return self._llm_client, self._llm_model
        try:
            from tandem_scholar.core.model_router import ModelRouter
            from tandem_scholar.config import CLOUD_MODEL

            router = ModelRouter()
            if router.cloud_client is None:
                raise RuntimeError("No cloud client available")
            return router.cloud_client, CLOUD_MODEL
        except Exception:
            raise RuntimeError("Cannot initialize LLM client for KG extraction. " "Pass llm_client explicitly or configure CLOUD_API_KEY.")

    # ------------------------------------------------------------------
    # 核心：添加单篇论文
    # ------------------------------------------------------------------
    def add_paper(
        self,
        paper_path: str | Path,
        paper_id: str = "",
        vector_store=None,
        graph_store=None,
        hierarchical=None,
    ) -> dict[str, Any]:
        """
        处理单篇论文：读取 → 切分 → 向量 → 图谱 → （可选）摘要。

        Parameters
        ----------
        paper_path : str | Path
            论文 Markdown 文件路径。
        paper_id : str
            论文标识符（为空则从文件名推断）。
        vector_store : VectorStore | None
            已有的 VectorStore 实例（为 None 则自动创建）。
        graph_store : GraphStore | None
            已有的 GraphStore 实例。
        hierarchical : HierarchicalSummary | None
            已有的 HierarchicalSummary 实例。

        Returns
        -------
        dict
            {"paper_id": str, "chunks": int, "entities": int, "relations": int, "status": str}
        """
        path = Path(paper_path)
        if not path.exists():
            return {"error": f"File not found: {paper_path}", "status": "failed"}

        # 推断 paper_id
        if not paper_id:
            paper_id = path.stem

        # 跳过已处理
        if paper_id in self._processed_ids:
            return {"paper_id": paper_id, "status": "skipped", "reason": "already processed"}

        # 1. 读取并清理文本
        try:
            md_text = path.read_text(encoding="utf-8")
        except Exception as e:
            return {"error": f"Read error: {e}", "status": "failed"}

        cleaned = self._clean_markdown(md_text)
        if len(cleaned) < 50:
            return {"paper_id": paper_id, "status": "skipped", "reason": f"text too short ({len(cleaned)} chars)"}

        # 2. 切分 Chunk
        chunks = self._chunk_text(cleaned)
        if not chunks:
            return {"paper_id": paper_id, "status": "skipped", "reason": "no chunks generated"}

        chunk_ids = [c["chunk_id"] for c in chunks]

        # 3. 写入向量库
        vs = vector_store
        if vs is None:
            from tandem_scholar.memory.forms.flat_memory import VectorStore

            vs = VectorStore()
            vs.connect()

        vs.add(
            ids=chunk_ids,
            documents=[c["text"] for c in chunks],
            metadatas=[{"paper_id": paper_id, "chunk_index": i} for i, _ in enumerate(chunks)],
        )

        # 4. LLM 抽取知识图谱
        extract_text = cleaned[: self._kg_extract_max_chars]
        kg_data = self._extract_kg(extract_text, paper_id)

        # 5. 写入图谱
        gs = graph_store
        if gs is None:
            from tandem_scholar.memory.forms.planar_memory import GraphStore

            gs = GraphStore()
            gs.connect()

        self._write_kg_to_graph(gs, paper_id, chunk_ids, kg_data)

        # 6. 可选：生成分层摘要
        if hierarchical is not None:
            try:
                hierarchical.summarize(paper_id)
            except Exception:
                pass  # 摘要失败不阻塞主流程

        self._processed_ids.add(paper_id)

        return {
            "paper_id": paper_id,
            "chunks": len(chunks),
            "entities": len(kg_data.get("entities", [])),
            "relations": len(kg_data.get("relations", [])),
            "status": "success",
        }

    # ------------------------------------------------------------------
    # 批量添加
    # ------------------------------------------------------------------
    def add_paper_batch(
        self,
        paper_paths: list[str],
        paper_md_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """
        批量处理论文。

        如果提供了 paper_md_dir，会在该目录下递归搜索所有 .md 文件。
        """
        if paper_md_dir:
            md_dir = Path(paper_md_dir)
            paths = [str(p) for p in md_dir.rglob("*.md") if p.stat().st_size > 50]
        else:
            paths = paper_paths

        results = {"total": len(paths), "success": 0, "skipped": 0, "failed": 0, "details": []}

        for p in paths:
            r = self.add_paper(p)
            results["details"].append(r)
            status = r.get("status", "failed")
            if status == "success":
                results["success"] += 1
            elif status == "skipped":
                results["skipped"] += 1
            else:
                results["failed"] += 1

        return results

    # ------------------------------------------------------------------
    # 文本处理（从 build_kg_vec_offline.py 提取）
    # ------------------------------------------------------------------
    @staticmethod
    def _clean_markdown(md_text: str) -> str:
        """清理 Markdown：移除图片、HTML 标签、多余空行。"""
        text = re.sub(r"!\[.*?\]\(.*?\)", "", md_text)
        text = re.sub(r"<[^>]+>", "", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def _chunk_text(self, text: str) -> list[dict]:
        """基于段落边界的滑动窗口切分。"""
        paragraphs = text.split("\n\n")
        chunks = []
        current_words: list[str] = []
        current_count = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            para_words = para.split()
            para_len = len(para_words)

            if current_count + para_len <= self._chunk_size:
                current_words.extend(para_words)
                current_count += para_len
            else:
                if current_words:
                    chunks.append({"chunk_id": str(uuid.uuid4()), "text": " ".join(current_words)})
                overlap_words = current_words[-self._chunk_overlap :] if self._chunk_overlap > 0 and current_words else []
                current_words = overlap_words + para_words
                current_count = len(current_words)

        if current_words:
            chunks.append({"chunk_id": str(uuid.uuid4()), "text": " ".join(current_words)})

        return chunks

    # ------------------------------------------------------------------
    # KG 抽取（基于 LLM）
    # ------------------------------------------------------------------
    def _extract_kg(self, text: str, paper_id: str) -> dict:
        """LLM 抽取实体和关系。"""
        prompt = f"""You are a knowledge graph extraction API. Extract entities and relationships from this academic paper excerpt.

CRITICAL: Output ONLY a JSON object with exactly two keys: "entities" and "relations".
Do NOT include "thought", "reasoning", or any other key.

Entity types: Method, Dataset, Metric, Task
Relation types: PROPOSES, USES, EVALUATED_ON, OUTPERFORMS, EXTENDS, COMPARED_WITH

Paper ID: {paper_id}

Text:
{text}

Example output:
{{
  "entities": [
    {{"name": "BERT", "type": "Method", "summary": "A bidirectional transformer pre-training method."}},
    {{"name": "GLUE", "type": "Dataset", "summary": "A benchmark for natural language understanding."}}
  ],
  "relations": [
    {{"source": "BERT", "target": "GLUE", "type": "EVALUATED_ON", "description": "BERT achieved 80.5% on GLUE."}}
  ]
}}

Output ONLY the JSON:"""

        try:
            client, model = self._get_llm()
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": ("You are a structured data extraction API. " "Output ONLY valid JSON with 'entities' and 'relations' keys. " "Never include 'thought', 'reasoning', or explanations."),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                response_format={"type": "json_object"},
            )

            import json

            raw = response.choices[0].message.content
            result = json.loads(raw)

            # 验证并规范化
            entities = result.get("entities", [])
            relations = result.get("relations", [])
            return {
                "entities": entities,
                "relations": relations,
            }

        except Exception as e:
            return {"entities": [], "relations": [], "error": str(e)}

    # ------------------------------------------------------------------
    # 写入 Neo4j
    # ------------------------------------------------------------------
    @staticmethod
    def _write_kg_to_graph(
        gs,  # GraphStore
        paper_id: str,
        chunk_ids: list[str],
        kg_data: dict,
    ) -> None:
        """将抽取结果写入 GraphStore 的 Neo4j。"""
        if not gs.is_connected:
            return

        try:
            with gs._driver.session() as session:
                # Paper 节点
                session.run(
                    "MERGE (p:Paper {id: $paper_id}) SET p.chunk_ids = $chunk_ids",
                    paper_id=paper_id,
                    chunk_ids=chunk_ids,
                )

                # 实体节点
                valid_labels = {"Method", "Dataset", "Metric", "Task"}
                for ent in kg_data.get("entities", []):
                    name = ent.get("name", "").strip()
                    etype = ent.get("type", "Method").strip()
                    summary = ent.get("summary", "").strip()
                    if not name:
                        continue
                    if etype not in valid_labels:
                        etype = "Method"
                    try:
                        session.run(
                            f"MERGE (e:{etype} {{name: $name}}) " "SET e.summary = COALESCE($summary, e.summary, ''), " "e.paper_count = COALESCE(e.paper_count, 0)",
                            name=name,
                            summary=summary or "",
                        )
                    except Exception:
                        pass

                # 关系边
                valid_rels = {"PROPOSES", "USES", "EVALUATED_ON", "OUTPERFORMS", "EXTENDS", "COMPARED_WITH"}
                for rel in kg_data.get("relations", []):
                    source = rel.get("source", "").strip()
                    target = rel.get("target", "").strip()
                    rtype = rel.get("type", "RELATED_TO").strip()
                    description = rel.get("description", "").strip()
                    if not source or not target:
                        continue
                    if rtype not in valid_rels:
                        rtype = "RELATED_TO"
                    try:
                        session.run(
                            """
                            MATCH (s:Method|Dataset|Metric|Task {name: $source})
                            MATCH (t:Method|Dataset|Metric|Task {name: $target})
                            MERGE (s)-[r:RELATES_TO {type: $rtype}]->(t)
                            SET r.description = COALESCE($desc, r.description, ''),
                                r.source_paper = COALESCE(r.source_paper, []) + [$paper_id]
                            """,
                            source=source,
                            target=target,
                            rtype=rtype,
                            desc=description or "",
                            paper_id=paper_id,
                        )
                    except Exception:
                        pass

        except Exception:
            pass  # 写入失败不阻塞

    # ------------------------------------------------------------------
    # 便捷方法
    # ------------------------------------------------------------------
    def add_paper_from_text(self, md_text: str, paper_id: str, vector_store=None, graph_store=None) -> dict[str, Any]:
        """
        直接从 Markdown 文本添加论文（无需文件）。

        用于从 API 或外部源获取论文文本后直接入库。
        """
        import tempfile

        with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False, encoding="utf-8") as f:
            f.write(md_text)
            tmp_path = f.name

        try:
            return self.add_paper(tmp_path, paper_id, vector_store, graph_store)
        finally:
            Path(tmp_path).unlink(missing_ok=True)
