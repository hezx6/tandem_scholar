---
name: search-paper
description: >
  Four-layer degradation search with locality-first:
  Layer 0: Manuscript Memory + ref.bib (local)
  → Layer 1: Knowledge Graph (Neo4j)
  → Layer 2: Vector RAG (ChromaDB, requires paper_ids from L0/L1)
  → Layer 3: External API (arXiv).
---
Hit-and-return at each layer. Always start from Layer 0.
trigger_keywords:
  - "search paper"
  - "find papers"
  - "search literature"
  - "look up paper"
  - "找论文"
  - "搜索文献"
  - "查找方法"
  - "compare methods"
---
# Search Paper Skill — Locality-First Four-Layer Degradation
遵循「**本地优先，图谱次之，向量补充，API 保底**」原则。
```
need info about X
  │
  ├─ Layer 0: Manuscript Memory + ref.bib
  │   ├─ Hit  → return citation key, paper_id, citing section
  │   └─ Miss → fall through
  │
  ├─ Layer 1: Knowledge Graph (Neo4j) search_entity
  │   ├─ Hit  → return entity + paper_ids
  │   └─ Miss / Error → fall through
  │
  ├─ Layer 2: Vector RAG (ChromaDB) retrieve_chunks
  │   │  ⚠️ REQUIRES paper_ids from L0 or L1
  │   ├─ Has paper_ids → query with ids → Hit/Miss
  │   └─ No paper_ids → SKIP (cannot work without ids)
  │
  └─ Layer 3: External API (arXiv) search_papers
      └─ Always returns (even if empty)
```
## 核心原则
1. **命中即止** — 某层命中有效结果就返回，不继续后续层
2. **Layer 2 不可独立使用** — retrieve_chunks 必须有 paper_ids，
   无 ids 时直接跳到 Layer 3
3. **失败即跳过** — 工具报错（如 chromadb 缺失）等同于 Miss，
   不重试，直接降级
4. **去重** — 相同意图的搜索不执行第二次（见去重规则）
5. **本地永远优先** — 即使 KG 可用，也先查手稿和参考文献
---
## Layer 0: Manuscript Memory + ref.bib（本地优先）
**适用场景**: 目标概念/方法**可能在当前论文中被引用**。
### 步骤
```
Step 0a: 检查 Manuscript Memory
  - 目标方法名是否出现在 section 列表的摘要中？
  - 是否在 Related Work 段落被提及？
  → 若是，记录 citation key + 出现的 section
Step 0b: 查询 ref.bib
  - 用 grep/bash 在 ref.bib 中搜索方法名
  - 提取 citation_key + paper_id (arXiv ID / DOI)
  → 若找到，你已拥有精确 ID，无需搜索
```
### 命中判定
| 条件 | 结果 |
|------|------|
| ref.bib 中找到精确 paper_id | ✅ **强命中** — 直接进入精确获取阶段 |
| Manuscript Memory 中有描述 | ✅ **弱命中** — 可补充 Layer 1/2 获取更多细节 |
| 两者都无 | ❌ Miss — 降级到 Layer 1 |
### 命中后的操作
```
# 强命中：直接获取，不搜不猜
get_paper(paper_id="<from ref.bib>")  # 精确获取
# 弱命中：先读手稿中的描述，再决定是否需要更多信息
read_file(path="manuscript/manuscript.tex", startLine=..., endLine=...)
```
### 示例
用户问: "Compare HiBRA and Arrow"
```
Layer 0a: Manuscript Memory 中 "Arrow" 出现在 Related Work 段
Layer 0b: ref.bib 搜索 → @misc{Arrow, eprint={2505.11916}}
→ 强命中！直接 get_paper(paper_id="2505.11916")
→ 不需要 search_entity / search_papers
```
---
## Layer 1: Knowledge Graph 实体搜索
**适用场景**: 目标概念**不在当前论文中**，但可能在已索引的学术知识库中。
```
search_entity(entity_name="<概念名>", entity_type="Method|Dataset|Metric|Task")
```
### 命中判定
| 返回 | 结果 |
|------|------|
| entities 列表非空 | ✅ 命中 |
| 空列表 / "not found" | ❌ Miss |
| **工具报错**（如 chromadb missing） | ❌ Error → 直接降级，**不重试** |
### ⚠️ 故障处理
```
IF search_entity raises exception:
  → 视为 Miss，跳到 Layer 2 或 Layer 3
  → 不重试相同调用（失败会被缓存）
  → 告知用户: "Knowledge Graph 暂时不可用，使用其他搜索方式"
```
### 命中后：可选补充 retrieve_chunks
Layer 1 返回了 paper_ids，若需要**精确数据/引文**：
```
retrieve_chunks(
  paper_ids=["<id1>", "<id2>"],  # 来自 Layer 1
  query="<具体问题>",
  top_k=3
)
```
---
## Layer 2: Vector RAG 原文检索
**⚠️ 前置条件：必须有 paper_ids**
Layer 2 **不是独立降级层**，而是 Layer 0/1 命中后的**补充层**。
```
retrieve_chunks(
  paper_ids=["<id1>", "<id2>"],  # 必填！来自 L0 或 L1
  query="<具体自然语言问题>",
  top_k=3
)
```
### 为什么不能独立使用？
`retrieve_chunks` 在 paper_ids 为空时只能做全库模糊搜索，
效果远不如 `search_papers`。所以：
| 有 paper_ids？ | 操作 |
|---------------|------|
| ✅ 有（来自 L0/L1） | 执行 retrieve_chunks |
| ❌ 没有 | **跳过 Layer 2**，直接 Layer 3 |
### 命中判定
| 返回 | 结果 |
|------|------|
| chunks 列表非空 | ✅ 命中 |
| 空列表 | ❌ Miss → 降级到 Layer 3 |
| **工具报错** | ❌ Error → 降级到 Layer 3 |
---
## Layer 3: arXiv API 外部搜索
**适用场景**: 前三层都 Miss / Error，需要搜索本地未索引的新内容。
```
search_papers(
  query="<搜索关键词>",
  source="arxiv",
  max_results=5
)
```
### 查询构造规则
❌ 差的查询:
```
"Arrow LLM inference serving system"
  → 返回 "Arrow of Time" 物理论文
```
✅ 好的查询:
```
"Arrow adaptive scheduling disaggregated LLM inference"
  → 精确命中目标论文
```
**构造原则**:
1. 包含方法的**全称或显著特征词**（而非常见英语词）
2. 包含**领域限定词**（LLM, serving, inference, disaggregated）
3. 用引号包裹**专有名词**（`"Arrow" LLM scheduling`）
4. 避免纯通用词（system, approach, framework 单独出现无区分度）
### 命中后的操作
```
# 获取更多细节
get_paper(paper_id="<arxiv_id>")
# 获取引用条目
get_paper(paper_id="<arxiv_id>", format="bibtex")
```
---
## 去重规则
### 规则 1: 精确去重
同一 tool + 同一参数 = 不执行第二次。
检查对话历史中是否已有相同调用。
### 规则 2: 意图去重
同一**搜索意图**的不同表述 = 不执行第二次。
```
# 这些搜的是同一个东西，只执行第一次
search_papers("Arrow LLM inference serving system")         ← 执行
search_papers("Arrow adaptive scheduler LLM inference")     ← 跳过
search_papers('"Arrow" LLM serving system prefill decode')  ← 跳过
```
判断方法：若前一次搜索已返回相关结果，后续同意图搜索直接复用。
### 规则 3: 失败去重
同一 tool + 同一参数失败过 = **不重试**。
```
search_entity("HiBRA") → Error: chromadb missing
search_entity("HiBRA") → ❌ 不要再试了，直接降级
```
---
## 完整工作流示例
### 示例 1: 用户问 "Compare HiBRA and Arrow"
```
Layer 0a: Manuscript Memory → "Arrow" 在 Related Work 中被引用
Layer 0b: ref.bib → Arrow = arXiv:2505.11916, HiBRA = 本论文自身
         → 强命中！
         
get_paper(paper_id="2505.11916") → 获取 Arrow 摘要
read_file(path="manuscript/manuscript.tex", startLine=113, endLine=122)
         → 读取 Related Work 中 Arrow 的描述
→ 综合已有信息输出对比，无需进入 Layer 1-3
```
### 示例 2: 用户问 "Explain how FlashAttention works"
```
Layer 0: Manuscript Memory → FlashAttention 未被引用
       ref.bib → 未找到
       → Miss
Layer 1: search_entity(entity_name="FlashAttention")
       → Hit! 返回定义 + paper_ids=["2305.14135"]
Layer 2 (可选): retrieve_chunks(
         paper_ids=["2305.14135"],
         query="FlashAttention algorithm explanation",
         top_k=3
       )
       → Hit! 返回原文 chunks
→ 返回结果
```
### 示例 3: 用户问 "Latest advances in Mixture-of-Experts for LLMs"
```
Layer 0: 本地未引用 → Miss
Layer 1: search_entity("Mixture-of-Experts") → Miss 或过时
Layer 2: 无 paper_ids → 跳过
Layer 3: search_papers(
         query="Mixture of Experts LLM 2025 2026",
         source="arxiv",
         max_results=5
       )
       → Hit! 返回最新论文
→ 返回结果
```
### 示例 4: KG 故障场景
```
Layer 0: 本地未引用 → Miss
Layer 1: search_entity("LoRA") → Error: "No module named chromadb"
       → 跳过，不重试
Layer 2: 无 paper_ids → 跳过
Layer 3: search_papers(
         query='"LoRA" low-rank adaptation large language model',
         source="arxiv",
         max_results=5
       )
       → Hit!

