---
name: latex-writing
description: LaTeX best practices for academic papers — common packages, math mode, tables, figures, and bibliography management.
---

# LaTeX Writing Skill

You now have expertise in LaTeX for academic paper writing. Follow these conventions.

## Document Setup

```latex
\documentclass[11pt]{article}  % or IEEEtran, elsarticle, neurips_2025, etc.

% Essential packages
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{microtype}          % better typography
\usepackage{graphicx}           % figures
\usepackage{booktabs}           % professional tables
\usepackage{hyperref}           % clickable links
\usepackage[backend=biber,style=ieee]{biblatex}  % bibliography
\addbibresource{references.bib}
```

## Math Mode Conventions

- Use `$...$` for inline math, `\[...\]` for display math.
- Multi-letter identifiers: `\mathit{CNN}` or `\mathrm{ReLU}`.
- Operators: `\arg\max`, `\log`, `\sin`, `\mathbb{E}`.
- Aligned equations:

```latex
\begin{align}
  L(\theta) &= \frac{1}{N} \sum_{i=1}^{N} \ell(f(x_i;\theta), y_i) \\
  \theta^* &= \arg\min_\theta L(\theta)
\end{align}
```

## Tables (booktabs style)

```latex
\begin{table}[t]
  \centering
  \caption{Comparison of methods on benchmark X.}
  \label{tab:comparison}
  \begin{tabular}{lccc}
    \toprule
    Method & Accuracy & F1 & Time (s) \\
    \midrule
    Ours   & 94.2\%   & 0.91 & 12.3 \\
    Baseline A & 91.8\% & 0.87 & 18.7 \\
    Baseline B & 90.1\% & 0.84 & 25.1 \\
    \bottomrule
  \end{tabular}
\end{table}
```

## Figures

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{figures/architecture.pdf}
  \caption{Overview of the proposed architecture.}
  \label{fig:architecture}
\end{figure}
```

- Use vector formats (PDF, EPS) for diagrams.
- Use consistent font sizes across all figures.
- Every figure must have a caption that explains *what* the reader should see.

## Citations

```latex
% Parenthetical
Recent work \cite{he2016deep} showed that...

% Inline
\citet{vaswani2017attention} proposed the Transformer architecture.

% Multiple citations
Several approaches \cite{he2016deep,vaswani2017attention,devlin2019bert}...
```

## Compilation

```bash
# Recommended: latexmk (auto-runs bibtex, multiple passes)
latexmk -pdf -interaction=nonstopmode paper.tex

# Manual path:
pdflatex paper.tex
biber paper        # or bibtex paper
pdflatex paper.tex
pdflatex paper.tex
```

## Common Pitfalls

- Don't scale tables/figure boxes to fit (`\resizebox` — adjusts font size!).
- Don't use `\def` — use `\newcommand`.
- Always put `\label` **after** `\caption` for correct cross-referencing.
- Escape underscores in URLs: `\_`.
