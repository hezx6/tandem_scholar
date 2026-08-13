# RAGAS Evaluation Pipeline

对比 **纯向量 / 纯 BM25 / 混合检索(α)** 三种检索模式的检索侧 + 生成侧评估。
（不含 GraphRAG，用户明确排除。）

## 目录结构

```
evaluation/
├── config.py                  # 评估参数（模式、K、prompt、缓存路径）
├── _compat.py                 # ragas 0.4.3 兼容 shim（必须先导入）
├── dataset/
│   ├── generate_dataset.py    # 半自动生成 50 题（LLM + 自动标定 golden）
│   └── review_dataset.py      # 审核工具（打印/标记/导出正式集）
├── backends/retrievers.py     # 统一检索后端（vector/bm25/hybrid，绕过 KG_MAX_CHUNKS 截断）
├── metrics/retrieval_metrics.py  # Recall@K / MRR / Precision@K（自实现）
├── pipeline/
│   ├── run_retrieval_eval.py  # 检索侧评估（本地计算，零 LLM 成本）
│   └── run_generation_eval.py # 生成侧评估（RAGAS faithfulness/answer_relevancy）
└── reports/                   # 结果 jsonl + Markdown 报告 + LaTeX 表 + ragas 缓存
```

## 使用流程

### 1. 生成数据集（已生成 50 题草稿）

```bash
# 全量生成（easy 15 / medium 20 / hard 15）
uv run python -m tandem_scholar.evaluation.dataset.generate_dataset --difficulty all
```

### 2. 人工审核（关键步骤）

```bash
# 打印全部待审题目（question/golden/chunks/难度）
uv run python -m tandem_scholar.evaluation.dataset.review_dataset --draft
# 只看未审核 + 某难度
uv run python -m tandem_scholar.evaluation.dataset.review_dataset --draft --unreviewed-only --filter hard
```

在 `questions.draft.jsonl` 中逐题核验：
- `difficulty` 是否符合定义
- `golden_answer` 是否准确、仅基于 golden chunks
- `golden_chunk_ids` 是否完整
- 通过则 `"reviewed": true`，不通过则修正或删除

审核后导出正式数据集：

```bash
uv run python -m tandem_scholar.evaluation.dataset.review_dataset --approve-all
```

### 3. 检索侧评估（Recall@K / MRR，无 LLM 成本）

```bash
uv run python -m tandem_scholar.evaluation.pipeline.run_retrieval_eval
# 自定义模式/K
uv run python -m tandem_scholar.evaluation.pipeline.run_retrieval_eval \
    --modes vector bm25 'hybrid(0.25)' 'hybrid(0.5)' 'hybrid(0.75)' --k-values 1 3 5
```

输出：`reports/retrieval_report.md`（chunk-level + paper-level 两套表 + LaTeX + 失败案例）。

### 4. 生成侧评估（RAGAS，有 LLM 成本）

```bash
uv run python -m tandem_scholar.evaluation.pipeline.run_generation_eval
# 控制并发 / 清评判缓存
uv run python -m tandem_scholar.evaluation.pipeline.run_generation_eval --concurrency 2 --clear-cache
```

输出：`reports/generation_report.md`（faithfulness / answer_relevancy 表 + LaTeX + 低可信样例）。
支持断点续跑（已完成 `(qid, mode)` 自动跳过）、失败重试、RAGAS 评判持久缓存。

## 关键设计说明

- **两种检索粒度**：chunk-level（严格，golden_chunk_ids）与 paper-level（宽松，golden_paper_ids）。
  chunk 切分会导致向量检索被低估，双粒度可诊断。
- **公平性**：统一后端直接调用原始检索方法，绕过 `KG_MAX_CHUNKS=5` 截断；
  修正 `alpha=0 ≠ 纯向量` 的路径差异。
- **judge 固定**：云端 `CLOUD_MODEL`（temperature=0），RAGAS 评判带持久缓存，可复现、可复用。

## 迭代优化入口（阶段 5）

- **α**：改 `evaluation/config.py` 中 `RETRIEVAL_MODES`，重跑检索评估
- **k1/b**：改主 `config.py` 的 `BM25_K1/BM25_B`
- **chunk 大小**：改 `build_kg_vec_offline.py` 的切分参数后重建索引
- **Prompt**：改 `evaluation/config.py` 的 `GENERATION_SYSTEM_PROMPT`，重跑生成评估
