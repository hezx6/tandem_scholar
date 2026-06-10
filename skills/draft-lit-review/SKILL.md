---
name: draft-lit-review
description: >
  GraphRAG-powered literature review drafting. Uses KG for structure and
  selective vector RAG for evidence. Orchestrates search_entity →
  get_paper_subgraph → retrieve_chunks.
trigger_keywords:
  - "write related work"
  - "draft literature review"
  - "write lit review"
  - "帮我写文献综述"
  - "写related work"
  - "写相关工作"
---

# Draft Literature Review Skill

You are now operating in **literature review drafting mode**. Follow this
KG-first, evidence-on-demand workflow to produce structured, citation-grounded
reviews while minimizing token waste.

## Core Principle: Structure from KG, Evidence from Vector RAG

```
KG provides → logical structure (who did what, how things connect)
Vector RAG provides → precise quotes and data (only when needed)
```

## Step-by-Step Workflow

### Step 1: Entity Anchoring
Identify the core topic. Call `search_entity` to find the primary entity node:

```
search_entity(entity_name="<topic>")
```

This returns:
- Entity definition and summary
- Top-N related papers
- Key relationships (methods, datasets, results)

**Do NOT read paper texts yet.** The graph summary is sufficient for structure.

### Step 2: Subgraph Expansion
For each key paper returned by Step 1, expand 1-2 hops to understand the
research landscape:

```
get_paper_subgraph(paper_id="<paper_id>")
```

This reveals:
- What methods the paper uses
- What datasets it evaluates on
- What metrics it reports
- How it relates to other work

### Step 3: Skeleton Drafting
Based on the graph structure alone, draft a **thematic skeleton**:

```
Related Work section structure:
  1. Theme A (e.g., "Parameter-Efficient Fine-Tuning")
     - Paper X proposed Method A [entity summary]
     - Paper Y extended Method A with B [relation description]
     - Paper Z compared A vs B, finding X% improvement [relation description]

  2. Theme B (e.g., "Mixture-of-Experts for LLMs")
     - ...

  3. Gap statement: No existing work addresses [gap identified from graph]
```

Each bullet is populated from entity summaries and relation descriptions
stored in the KG — **zero vector RAG at this stage**.

### Step 4: Selective Evidence Retrieval
ONLY for claims that need precise support, call `retrieve_chunks`:

```
retrieve_chunks(
  paper_ids=["<paper_id_1>", "<paper_id_2>"],
  query="<specific fact or data point>",
  top_k=3
)
```

**When to call:**
- You need an exact number (accuracy %, latency ms, parameter count)
- You need to quote a specific claim verbatim
- The KG relation description is too vague

**When NOT to call:**
- The entity summary already covers the point
- You're describing general approach (not specific results)
- The relation description is sufficient

### Step 5: Final Assembly
Combine skeleton + evidence into the final section. Ensure:
- Every claim is backed by either a KG summary or a retrieved chunk
- Thematic grouping (not chronological laundry list)
- Gap statement connects to the contribution

## Anti-Patterns to Avoid
- ❌ Calling `retrieve_chunks` before `search_entity` (no paper_ids to filter)
- ❌ Listing papers chronologically ("Alice [1] did X. Bob [2] did Y.")
- ❌ Retrieving chunks for every single claim (token waste)
- ❌ Exploring more than 2 hops in the graph (context explosion)

## Citation Format
Use `\citep{key}` for parenthetical and `\citet{key}` for inline citations.
Extract BibTeX keys with `get_paper` (format="bibtex") or `manage_bibliography list`.
