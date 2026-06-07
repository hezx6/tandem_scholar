#!/usr/bin/env python3
"""
build_kg_vec_offline.py

离线构建 GraphRAG 双轨库（向量库 + 知识图谱）
==========================================
前置步骤：
  1. 使用 MinerU CLI 批量解析 PDF：
     mineru -p paper_kg/paper_pdf/ -o paper_kg/paper_md/
  2. 确保 Neo4j 数据库已启动
  3. 确保本地 LLM 服务已启动（用于图谱抽取）

输出：
  - ChromaDB 向量库（持久化到 paper_kg/chroma_db）
  - Neo4j 知识图谱（实体、关系、双轨锚点 chunk_ids）
"""

import os
import glob
import json
import uuid
import re
import time
from typing import List, Dict, Any, Optional

from neo4j import GraphDatabase
import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI

# ======================== 配置区 ========================

# --- 路径配置 ---
PDF_DIR = "paper_kg/paper_pdf"
MARKDOWN_DIR = "paper_kg/paper_md"
CHROMA_PERSIST_DIR = "paper_kg/chroma_db"

# --- 向量库配置 ---
EMBEDDING_MODEL_NAME = "/home/hzx/tandem-scholar/paper_kg/Models/BAAI/bge-large-en-v1.5"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
BATCH_EMBED_SIZE = 64

# --- Neo4j 配置 ---
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "asdfghjk"

# --- 本地 LLM 配置（用于图谱抽取）---
LLM_API_BASE = "http://localhost:8000/v1"
LLM_MODEL_NAME = "qwopus3.5-9B-coder"
LLM_MAX_RETRIES = 3
LLM_RETRY_DELAY = 2

# --- 图谱抽取配置 ---
KG_EXTRACT_MAX_CHARS = 3000

# ========================================================


class VectorDBBuilder:
    """向量库构建器（ChromaDB + BGE）"""

    def __init__(self, persist_dir: str, embedding_model_name: str):
        self.model = SentenceTransformer(embedding_model_name)
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(name="academic_papers", metadata={"hnsw:space": "cosine"})
        print(f"[VectorDB] Initialized with model: {embedding_model_name}")

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """批量编码文本，返回归一化后的向量"""
        prefixed = ["passage: " + t for t in texts]
        embeddings = self.model.encode(prefixed, batch_size=BATCH_EMBED_SIZE, normalize_embeddings=True, show_progress_bar=False)
        return embeddings.tolist()

    def add_chunks(self, paper_id: str, chunks: List[Dict]):
        """将 Chunk 批量写入向量库"""
        if not chunks:
            return

        texts = [c["text"] for c in chunks]
        ids = [c["chunk_id"] for c in chunks]
        metadatas = [{"paper_id": paper_id, "chunk_index": i} for i, c in enumerate(chunks)]
        embeddings = self.embed_texts(texts)

        batch_size = 100
        for i in range(0, len(ids), batch_size):
            self.collection.add(
                embeddings=embeddings[i : i + batch_size],
                documents=texts[i : i + batch_size],
                ids=ids[i : i + batch_size],
                metadatas=metadatas[i : i + batch_size],
            )

        print(f"[VectorDB] Added {len(chunks)} chunks for paper: {paper_id}")


class KnowledgeGraphBuilder:
    """知识图谱构建器（Neo4j + LLM 抽取）"""

    def __init__(self, uri: str, user: str, password: str, llm_client: OpenAI, llm_model: str):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.llm_client = llm_client
        self.llm_model = llm_model
        self._create_constraints()
        print(f"[KG] Connected to Neo4j at {uri}")

    def _create_constraints(self):
        """创建唯一性约束和索引，防止重复节点"""
        with self.driver.session() as session:
            # Paper 节点唯一性
            session.run("CREATE CONSTRAINT paper_id_unique IF NOT EXISTS FOR (p:Paper) REQUIRE p.id IS UNIQUE")
            # 各类型学术实体唯一性（按 name + type 组合）
            for label in ("Method", "Dataset", "Metric", "Task"):
                try:
                    session.run(f"CREATE CONSTRAINT {label.lower()}_name_unique IF NOT EXISTS " f"FOR (e:{label}) REQUIRE e.name IS UNIQUE")
                except Exception:
                    pass  # Neo4j 版本兼容
            # 全文索引：加速实体搜索
            try:
                session.run("CREATE FULLTEXT INDEX entity_ft IF NOT EXISTS " "FOR (e:Method|Dataset|Metric|Task) ON EACH [e.name, e.summary]")
            except Exception:
                pass

    def close(self):
        self.driver.close()

    def extract_kg_from_text(self, text: str, paper_id: str) -> Dict:
        """调用本地 LLM 从文本中抽取实体和关系（含摘要和关系描述）"""
        prompt = f"""You are an expert in academic knowledge graph extraction.
Extract entities and relationships from the following academic paper excerpt.

Entity types: Method, Dataset, Metric, Task
Relationship types: PROPOSES, USES, EVALUATED_ON, OUTPERFORMS, EXTENDS, COMPARED_WITH

The paper ID is: {paper_id}

Text content:
{text}

Please output STRICTLY in JSON format:
{{
  "entities": [
    {{
      "name": "LoRA",
      "type": "Method",
      "summary": "A parameter-efficient fine-tuning method that injects low-rank decomposition matrices into transformer layers, reducing trainable parameters by 10,000x compared to full fine-tuning."
    }}
  ],
  "relations": [
    {{
      "source": "LoRA",
      "target": "GLUE Benchmark",
      "type": "EVALUATED_ON",
      "description": "LoRA achieved 89.3 average score on GLUE, within 0.4% of full fine-tuning with only 0.01% of trainable parameters."
    }}
  ]
}}

CRITICAL RULES:
- Entity names must be normalized (e.g., "BERT" not "the BERT model", "LoRA" not "Low-Rank Adaptation")
- Every entity MUST have a "summary" field: one concise sentence describing what it is / what it does.
- Every relation MUST have a "description" field: one sentence capturing the key quantitative or qualitative finding. This is THE most important field — it condenses the paper's evidence into a retrievable fact.
- Only extract clearly stated entities and relationships. Do NOT fabricate.
- Entity type must be one of: Method, Dataset, Metric, Task
"""

        for attempt in range(LLM_MAX_RETRIES):
            try:
                response = self.llm_client.chat.completions.create(
                    model=self.llm_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,
                    response_format={"type": "json_object"},
                )
                result = json.loads(response.choices[0].message.content)

                if "entities" in result and "relations" in result:
                    return result
                else:
                    print(f"  [KG] LLM output missing keys, retry {attempt + 1}...")

            except json.JSONDecodeError:
                print(f"  [KG] LLM output not valid JSON, retry {attempt + 1}...")
            except Exception as e:
                print(f"  [KG] LLM call error: {e}, retry {attempt + 1}...")

            time.sleep(LLM_RETRY_DELAY)

        print(f"  [KG] Failed to extract KG after {LLM_MAX_RETRIES} retries")
        return {"entities": [], "relations": []}

    def write_to_neo4j(self, paper_id: str, chunk_ids: List[str], kg_data: Dict):
        """将论文节点、实体、关系写入 Neo4j，建立双轨锚点"""
        with self.driver.session() as session:
            # 1. 创建 Paper 节点，附加所有 chunk_ids
            session.run(
                "MERGE (p:Paper {id: $paper_id}) SET p.chunk_ids = $chunk_ids",
                paper_id=paper_id,
                chunk_ids=chunk_ids,
            )

            # 2. 创建实体节点（精细化标签：Method / Dataset / Metric / Task）
            for ent in kg_data.get("entities", []):
                name = ent.get("name", "").strip()
                etype = ent.get("type", "Method").strip()
                summary = ent.get("summary", "").strip()
                if not name:
                    continue
                # 规范化实体类型标签
                valid_labels = {"Method", "Dataset", "Metric", "Task"}
                if etype not in valid_labels:
                    etype = "Method"  # 默认归为 Method
                try:
                    session.run(
                        f"MERGE (e:{etype} {{name: $name}}) " f"SET e.summary = COALESCE($summary, e.summary, ''), " f"e.paper_count = COALESCE(e.paper_count, 0)",
                        name=name,
                        summary=summary or "",
                    )
                except Exception as e:
                    print(f"  [KG] Error creating entity '{name}' ({etype}): {e}")

            # 3. 创建关系边（带描述属性——省 token 的关键）
            for rel in kg_data.get("relations", []):
                source = rel.get("source", "").strip()
                target = rel.get("target", "").strip()
                rtype = rel.get("type", "RELATED_TO").strip()
                description = rel.get("description", "").strip()
                if not source or not target:
                    continue
                # 关系类型白名单
                valid_rels = {"PROPOSES", "USES", "EVALUATED_ON", "OUTPERFORMS", "EXTENDS", "COMPARED_WITH"}
                if rtype not in valid_rels:
                    rtype = "RELATED_TO"
                try:
                    session.run(
                        """
                        MATCH (s {name: $source})
                        MATCH (t {name: $target})
                        MERGE (s)-[r:RELATES_TO {type: $rtype}]->(t)
                        SET r.description = COALESCE($description, r.description, ''),
                            r.source_paper = COALESCE(r.source_paper, []) + [$paper_id]
                        """,
                        source=source,
                        target=target,
                        rtype=rtype,
                        description=description or "",
                        paper_id=paper_id,
                    )
                except Exception as e:
                    print(f"  [KG] Error creating relation '{source}'->'{target}': {e}")

        ent_count = len(kg_data.get("entities", []))
        rel_count = len(kg_data.get("relations", []))
        print(f"[KG] Wrote {ent_count} entities, {rel_count} relations for paper: {paper_id}")


# ======================== 文本处理函数 ========================


def find_markdown_for_paper(paper_id: str) -> Optional[str]:
    """
    在 MARKDOWN_DIR 中查找论文对应的 Markdown 文件。
    兼容 MinerU 多种输出结构：
      - paper_md/论文名/hybrid_auto/论文名.md  (新版默认)
      - paper_md/论文名/auto/论文名.md          (旧版)
      - paper_md/论文名/论文名.md                (无子目录)
    """
    # 精确匹配已知路径模式
    possible_paths = [
        os.path.join(MARKDOWN_DIR, paper_id, "hybrid_auto", f"{paper_id}.md"),
        os.path.join(MARKDOWN_DIR, paper_id, "auto", f"{paper_id}.md"),
        os.path.join(MARKDOWN_DIR, paper_id, f"{paper_id}.md"),
    ]
    for md_path in possible_paths:
        if os.path.exists(md_path) and os.path.getsize(md_path) > 50:
            return md_path

    # 兜底：递归搜索论文子目录，取最大的 .md
    paper_subdir = os.path.join(MARKDOWN_DIR, paper_id)
    if os.path.isdir(paper_subdir):
        md_files = []
        for root, dirs, files in os.walk(paper_subdir):
            for f in files:
                if f.endswith(".md"):
                    fp = os.path.join(root, f)
                    if os.path.getsize(fp) > 50:
                        md_files.append(fp)
        if md_files:
            md_files.sort(key=lambda x: os.path.getsize(x), reverse=True)
            return md_files[0]

    return None


def read_parsed_markdown(pdf_path: str) -> str:
    """读取 MinerU CLI 已解析好的 Markdown 文件"""
    paper_id = os.path.basename(pdf_path).replace(".pdf", "")

    md_path = find_markdown_for_paper(paper_id)
    if md_path:
        try:
            with open(md_path, "r", encoding="utf-8") as f:
                content = f.read()
            if content.strip():
                print(f"  Found markdown: {os.path.relpath(md_path, MARKDOWN_DIR)}")
                return content
        except Exception as e:
            print(f"  [WARN] Error reading {md_path}: {e}")

    print(f"  [WARN] Markdown not found for: {paper_id}")
    return ""


def clean_markdown(md_text: str) -> str:
    """清理 Markdown 文本：移除图片链接、多余空行等"""
    text = re.sub(r"!\[.*?\]\(.*?\)", "", md_text)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[Dict]:
    """文本切分：基于段落边界的滑动窗口切分"""
    paragraphs = text.split("\n\n")

    chunks = []
    current_chunk_words = []
    current_word_count = 0

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        para_words = para.split()
        para_word_count = len(para_words)

        if current_word_count + para_word_count <= chunk_size:
            current_chunk_words.extend(para_words)
            current_word_count += para_word_count
        else:
            if current_chunk_words:
                chunk_text_str = " ".join(current_chunk_words)
                chunks.append({"chunk_id": str(uuid.uuid4()), "text": chunk_text_str})

            overlap_words = current_chunk_words[-overlap:] if overlap > 0 and current_chunk_words else []
            current_chunk_words = overlap_words + para_words
            current_word_count = len(current_chunk_words)

    if current_chunk_words:
        chunk_text_str = " ".join(current_chunk_words)
        chunks.append({"chunk_id": str(uuid.uuid4()), "text": chunk_text_str})

    return chunks


# ======================== 主流程 ========================


def process_paper(pdf_path: str, vec_builder: VectorDBBuilder, kg_builder: KnowledgeGraphBuilder) -> bool:
    """处理单篇论文：读取 Markdown -> 切分 -> 写入向量库 -> 抽取图谱 -> 写入 Neo4j"""
    paper_id = os.path.basename(pdf_path).replace(".pdf", "")
    print(f"\n{'='*60}")
    print(f"Processing: {paper_id}")
    print(f"{'='*60}")

    # 1. 读取 MinerU 已解析的 Markdown
    md_text = read_parsed_markdown(pdf_path)
    if not md_text:
        print(f"  [SKIP] No markdown content for: {paper_id}")
        return False

    # 2. 清理文本
    cleaned_text = clean_markdown(md_text)
    if len(cleaned_text) < 50:
        print(f"  [SKIP] Text too short ({len(cleaned_text)} chars) for: {paper_id}")
        return False

    print(f"  Text length: {len(cleaned_text)} chars")

    # 3. 切分 Chunk
    chunks = chunk_text(cleaned_text)
    if not chunks:
        print(f"  [SKIP] No chunks generated for: {paper_id}")
        return False
    print(f"  Chunks generated: {len(chunks)}")

    # 4. 写入向量库
    vec_builder.add_chunks(paper_id, chunks)

    # 5. 抽取知识图谱
    extract_text = cleaned_text[:KG_EXTRACT_MAX_CHARS]
    kg_data = kg_builder.extract_kg_from_text(extract_text, paper_id)

    # 6. 写入 Neo4j
    chunk_ids = [c["chunk_id"] for c in chunks]
    kg_builder.write_to_neo4j(paper_id, chunk_ids, kg_data)

    print(f"  [DONE] {paper_id}: {len(chunks)} chunks, {len(kg_data.get('entities', []))} entities, {len(kg_data.get('relations', []))} relations")
    return True


def main():
    print("=" * 60)
    print("GraphRAG Offline Builder - Starting")
    print("=" * 60)
    print(f"PDF Directory:    {PDF_DIR}")
    print(f"Markdown Dir:     {MARKDOWN_DIR}")
    print(f"ChromaDB Dir:     {CHROMA_PERSIST_DIR}")
    print(f"Embedding Model:  {EMBEDDING_MODEL_NAME}")
    print(f"Neo4j URI:        {NEO4J_URI}")
    print(f"LLM API:          {LLM_API_BASE} ({LLM_MODEL_NAME})")
    print()

    # 初始化构建器
    vec_builder = VectorDBBuilder(CHROMA_PERSIST_DIR, EMBEDDING_MODEL_NAME)
    llm_client = OpenAI(base_url=LLM_API_BASE, api_key="not-needed")
    kg_builder = KnowledgeGraphBuilder(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, llm_client, LLM_MODEL_NAME)

    # 获取所有 PDF 文件列表
    pdf_files = sorted(glob.glob(os.path.join(PDF_DIR, "*.pdf")))

    if not pdf_files:
        print(f"[ERROR] No PDF files found in {PDF_DIR}")
        print("Please place your PDF files there and run MinerU first:")
        print(f"  mineru -p {PDF_DIR} -o {MARKDOWN_DIR}")
        return

    print(f"Found {len(pdf_files)} PDF files to process\n")

    # 预扫描：检测哪些论文有 Markdown
    print("[SCAN] Checking parsed markdown files...")
    has_md = 0
    no_md = []
    for pdf_file in pdf_files:
        paper_id = os.path.basename(pdf_file).replace(".pdf", "")
        if find_markdown_for_paper(paper_id):
            has_md += 1
        else:
            no_md.append(paper_id)
    print(f"[SCAN] {has_md}/{len(pdf_files)} papers have markdown")
    if no_md:
        print(f"[SCAN] Missing markdown for:")
        for name in no_md:
            print(f"  - {name}")
    print()

    # 处理论文
    success_count = 0
    skip_count = 0
    fail_count = 0

    for pdf_file in pdf_files:
        try:
            paper_id = os.path.basename(pdf_file).replace(".pdf", "")

            # 快速检查 Markdown 是否存在
            if not find_markdown_for_paper(paper_id):
                print(f"[SKIP] Markdown not found for: {paper_id} (run MinerU first)")
                skip_count += 1
                continue

            result = process_paper(pdf_file, vec_builder, kg_builder)
            if result:
                success_count += 1
            else:
                skip_count += 1

        except Exception as e:
            print(f"[ERROR] Failed to process {pdf_file}: {e}")
            import traceback

            traceback.print_exc()
            fail_count += 1
            continue

    # 清理
    kg_builder.close()

    # 汇总报告
    print("\n" + "=" * 60)
    print("Build Complete!")
    print("=" * 60)
    print(f"  Total PDFs:    {len(pdf_files)}")
    print(f"  Successful:    {success_count}")
    print(f"  Skipped:       {skip_count}")
    print(f"  Failed:        {fail_count}")
    print(f"\n  Vector DB at:  {os.path.abspath(CHROMA_PERSIST_DIR)}")
    print(f"  Knowledge Graph at: {NEO4J_URI}")
    print()


if __name__ == "__main__":
    main()
