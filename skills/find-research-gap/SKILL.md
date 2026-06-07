---
name: find-research-gap
description: >
  KG-powered research gap discovery. Analyzes the knowledge graph for
  under-explored connections, missing evaluations, and contradiction
  patterns to surface open problems.
trigger_keywords:
  - "research gap"
  - "find gap"
  - "open problem"
  - "what's missing"
  - "研究空白"
  - "还有什么问题"
  - "future work"
---

# Find Research Gap Skill

You are now operating in **research gap discovery mode**. Use the Knowledge
Graph to systematically identify under-explored areas in the literature.

## Core Principle: Gaps are Missing Edges

A research gap manifests in the KG as:
- A **Method** node that has no `EVALUATED_ON` edge to a specific **Dataset**
- A **Method** that has no `OUTPERFORMS` edge (uncontested, or unverified)
- A **Dataset** with few incoming edges (under-explored benchmark)
- Two **Methods** with no `COMPARED_WITH` edge (unexplored comparison)
- A **Task** with few connected methods (nascent area)

## Step-by-Step Workflow

### Step 1: Topic Anchoring
Start with the domain entity:

```
search_entity(entity_name="<domain>")
```

### Step 2: Cross-Section Analysis
For each key entity found, explore pairwise relations:

```
explore_relation(source_entity="<Method A>", target_entity="<Method B>")
```

If this returns "No relationship path found", that IS a gap —
these two methods have never been directly compared in the indexed literature.

### Step 3: Coverage Matrix Construction
Use `get_paper_subgraph` on key papers and `search_entity` on datasets
to build a mental coverage matrix:

```
            | Dataset X | Dataset Y | Dataset Z
Method A    |    ✅     |    ✅     |    ❌  ← GAP
Method B    |    ✅     |    ❌     |    ❌  ← GAP
Method C    |    ❌     |    ❌     |    ✅
```

The ❌ cells are potential research gaps.

### Step 4: Evidence Verification
For promising gaps, use `retrieve_chunks` to confirm the gap is real
(not just missing from the KG due to incomplete indexing):

```
retrieve_chunks(
  paper_ids=["<paper_id>"],
  query="<Method A> evaluated on <Dataset Z>"
)
```

If no relevant chunks are found, the gap is confirmed as unexplored.

### Step 5: Gap Report
Structure the output as:

```
## Research Gaps Identified

### Gap 1: [Descriptive Title]
- **Observation**: Method A has NOT been evaluated on Dataset Z
- **Significance**: Dataset Z represents [domain], where Method A's properties
  (efficiency, accuracy, etc.) could be particularly valuable
- **Related Work**: Method B was evaluated on Z [citation], Method A on X and Y
- **Feasibility**: [assessment based on available code/datasets]

### Gap 2: ...
```

## Gap Types to Look For

| Pattern | KG Signal | Significance |
|---------|-----------|-------------|
| Missing evaluation | Method → Dataset edge absent | Method unproven on important benchmark |
| Missing comparison | No COMPARED_WITH between two Methods | Relative strengths unknown |
| Contradiction ready | Two Papers → same Dataset, conflicting claims | Opportunity for resolution study |
| Sparse connections | Entity with < 3 edges | Under-explored area |
| Outperformance chain break | Method A→B→C but A↛C | Transitivity untested |

## Anti-Patterns
- ❌ Claiming a gap exists purely from missing KG edges (verify with retrieve_chunks)
- ❌ Listing gaps without explaining significance
- ❌ Ignoring that the KG is incomplete (not all papers are indexed)
