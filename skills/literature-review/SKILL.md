---
name: literature-review
description: Systematic literature review methodology — search strategy, paper screening, synthesis, and gap analysis.
---

# Literature Review Skill

You now have expertise in conducting systematic literature reviews. Follow this methodology when helping with related work sections or standalone surveys.

## Phase 1: Search Strategy

### Database Selection
Choose databases relevant to the field:
- **Computer Science / AI**: arXiv, DBLP, Semantic Scholar, ACM DL, IEEE Xplore
- **Biomedical**: PubMed, MEDLINE, Embase
- **General / Multidisciplinary**: Google Scholar, Web of Science, Scopus

### Query Construction
1. Identify key concepts from the research question.
2. For each concept, list synonyms and related terms.
3. Combine with Boolean operators:

```
("deep learning" OR "neural network") AND ("medical imaging" OR "radiology") AND ("segmentation" OR "detection")
```

4. Apply filters: date range, venue tier, language.

## Phase 2: Screening

### Title/Abstract Screening
- Remove duplicates.
- Exclude clearly irrelevant papers (different domain, different problem).
- Mark borderline papers for full-text review.

### Full-Text Screening
For each paper, answer:
1. Does it address the same problem?
2. Is the method comparable?
3. Are the results reported rigorously?
4. Is the paper from a reputable venue?

## Phase 3: Synthesis

### Thematic Grouping
Group papers by approach, not by date:

| Approach | Key Papers | Strengths | Limitations |
|----------|-----------|-----------|-------------|
| CNN-based | He 2016, Huang 2017 | Strong spatial features | Limited global context |
| Transformer | Dosovitskiy 2021, Liu 2021 | Global attention | Data-hungry |

### Gap Analysis Matrix
```
Dimension          | State of Art    | Gap
--------------------|-----------------|---------------------------
Model efficiency    | X achieves ...  | No work on mobile deployment
Data efficiency     | Y uses ...      | All methods need >100k samples
Fairness            | Z reports ...   | No bias analysis in most works
```

## Phase 4: Writing the Related Work Section

### Structure
```
1. Opening paragraph  →  Scope of the review
2. Theme A            →  Summary + critique
3. Theme B            →  Summary + critique
4. ...                →  ...
5. Closing paragraph  →  How your work differs
```

### Writing Principles
- **Summarise, then critique.** Don't just list papers — explain what they achieved and what they missed.
- **Be fair.** Acknowledge strengths before pointing out limitations.
- **Show the gap.** The reader should understand *why* your work is needed after reading this section.
- **Use consistent citation style.** Prefer `\citep` for parenthetical, `\citet` for inline.

### Anti-Patterns
- ❌ "Alice et al. [1] did X. Bob et al. [2] did Y. Charlie et al. [3] did Z."
- ✅ "Prior work has explored three main approaches to X. CNN-based methods [1,2] achieve strong results but require large labeled datasets. Transformer-based methods [3,4] address the data efficiency issue but introduce significant computational overhead..."
