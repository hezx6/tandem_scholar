#!/usr/bin/env python3
"""
build_vec_only.py — 仅重建向量库（ChromaDB + BGE）

用途：在更换 paper_pdf 文献后，仅重建向量库，跳过 Neo4j 知识图谱与 LLM 抽取。
复用 build_kg_vec_offline.py 中已验证的逻辑（VectorDBBuilder / chunk_text /
clean_markdown / read_parsed_markdown / find_markdown_for_paper），
因此请在 paper_kg/ 目录下运行本脚本，且需与 build_kg_vec_offline.py 同目录。

前置：
  1. 先用 MinerU 解析 PDF：mineru -p paper_kg/paper_pdf/ -o paper_kg/paper_md/
  2. 已安装构建依赖：chromadb、sentence-transformers、openai、torch

用法（在项目根目录）：
  python paper_kg/build_vec_only.py
"""

import os
import glob
import traceback

from build_kg_vec_offline import (
    VectorDBBuilder,
    find_markdown_for_paper,
    read_parsed_markdown,
    clean_markdown,
    chunk_text,
    PDF_DIR,
    MARKDOWN_DIR,
    CHROMA_PERSIST_DIR,
    EMBEDDING_MODEL_NAME,
)


def main():
    print("=" * 60)
    print("Vector-Only Builder - Starting")
    print("=" * 60)
    print(f"PDF Directory:    {PDF_DIR}")
    print(f"Markdown Dir:     {MARKDOWN_DIR}")
    print(f"ChromaDB Dir:     {CHROMA_PERSIST_DIR}")
    print(f"Embedding Model:  {EMBEDDING_MODEL_NAME}")
    print()

    vec_builder = VectorDBBuilder(CHROMA_PERSIST_DIR, EMBEDDING_MODEL_NAME)

    pdf_files = sorted(glob.glob(os.path.join(PDF_DIR, "*.pdf")))
    if not pdf_files:
        print(f"[ERROR] No PDF files found in {PDF_DIR}")
        return

    print(f"Found {len(pdf_files)} PDF files to process\n")

    # 预扫描：检测哪些论文已有 MinerU 解析的 Markdown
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

    success = 0
    skip = 0

    for pdf_file in pdf_files:
        try:
            paper_id = os.path.basename(pdf_file).replace(".pdf", "")

            if not find_markdown_for_paper(paper_id):
                print(f"[SKIP] Markdown not found for: {paper_id} (run MinerU first)")
                skip += 1
                continue

            md_text = read_parsed_markdown(pdf_file)
            if not md_text:
                print(f"  [SKIP] No markdown content for: {paper_id}")
                skip += 1
                continue

            cleaned = clean_markdown(md_text)
            if len(cleaned) < 50:
                print(f"  [SKIP] Text too short for: {paper_id}")
                skip += 1
                continue

            chunks = chunk_text(cleaned)
            if not chunks:
                print(f"  [SKIP] No chunks generated for: {paper_id}")
                skip += 1
                continue

            vec_builder.add_chunks(paper_id, chunks)
            success += 1
            print(f"  [DONE] {paper_id}: {len(chunks)} chunks")

        except Exception as e:
            print(f"[ERROR] Failed to process {pdf_file}: {e}")
            traceback.print_exc()
            skip += 1

    print("\n" + "=" * 60)
    print("Build Complete!")
    print("=" * 60)
    print(f"  Total PDFs:     {len(pdf_files)}")
    print(f"  Successful:     {success}")
    print(f"  Skipped/Failed: {skip}")
    print(f"  Vector DB at:   {os.path.abspath(CHROMA_PERSIST_DIR)}")
    print()


if __name__ == "__main__":
    main()
