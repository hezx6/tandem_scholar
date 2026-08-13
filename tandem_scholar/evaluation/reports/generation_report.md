# Generation-Side Evaluation Report (RAGAS)

Dataset: 3 questions | modes: ['vector', 'bm25', 'hybrid(0.5)'] | top_k: 3

## Overall
| Mode | **faithfulness** | **answer_relevancy** |
|---|---|---|
| vector | 0.333 | 0.248 |
| bm25 | 0.667 | 0.557 |
| hybrid(0.5) | 0.667 | 0.595 |

## Easy
| Mode | **faithfulness** | **answer_relevancy** |
|---|---|---|
| vector | 0.000 | 0.000 |
| bm25 | 1.000 | 0.865 |
| hybrid(0.5) | 1.000 | 0.955 |

## Medium
| Mode | **faithfulness** | **answer_relevancy** |
|---|---|---|
| vector | 1.000 | 0.743 |
| bm25 | 1.000 | 0.805 |
| hybrid(0.5) | 1.000 | 0.831 |

## Hard
| Mode | **faithfulness** | **answer_relevancy** |
|---|---|---|
| vector | 0.000 | 0.000 |
| bm25 | 0.000 | 0.000 |
| hybrid(0.5) | 0.000 | 0.000 |

## Low-faithfulness samples (<0.5)
- [vector] What mechanism does the proposed framework use to reduce communication overhead without co | f=0.00 ar=0.00
- [vector] A researcher reads the Nexus serving paper and the LLM-agent survey. What limitations of n | f=0.00 ar=0.00
- [bm25] A researcher reads the Nexus serving paper and the LLM-agent survey. What limitations of n | f=0.00 ar=0.00
- [hybrid(0.5)] A researcher reads the Nexus serving paper and the LLM-agent survey. What limitations of n | f=0.00 ar=0.00

## LaTeX table
```latex
\begin{table}[ht]
\centering
\small
\begin{tabular}{lcc}
\toprule
Mode & Faithfulness & Answer Relevancy \\
\midrule
vector & 0.333 & 0.248 \\
bm25 & 0.667 & 0.557 \\
hybrid(0.5) & 0.667 & 0.595 \\
\bottomrule
\end{tabular}
\caption{Generation metrics (difficulties: all).}
\label{tab:generation}
\end{table}
```
