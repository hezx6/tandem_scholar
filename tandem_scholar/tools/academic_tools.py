"""
Academic Tools — paper-writing-specific tools for Tandem Scholar.

These tools extend the base tool set with capabilities for:
  - Literature search and retrieval
  - LaTeX compilation and diagnostics
  - Citation management
  - Grammar and style checking

NOTE: Many of these are stubs that require external services
(arXiv API, Semantic Scholar, LanguageTool, etc.).  Implement
the handlers as those integrations are added.

Derived from: s19_mcp_plugin.py pattern (learn-claude-code)
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from tandem_scholar.config import MAX_TOOL_OUTPUT, WORKDIR
from tandem_scholar.core.tool_dispatch import ToolRegistry


# ---------------------------------------------------------------------------
# LaTeX compilation — real implementation
# ---------------------------------------------------------------------------
def compile_latex(main_file: str, output_dir: str = "") -> str:
    """
    Compile a LaTeX document through the full pdflatex→bibtex→pdflatex×2 chain.

    Parameters
    ----------
    main_file : str
        Path to the main .tex file, relative to workspace root.
    output_dir : str
        Optional output directory (defaults to same dir as main_file).

    Returns
    -------
    str
        Compilation summary with errors/warnings extracted from the log.
    """
    tex_path = (WORKDIR / main_file).resolve()
    if not tex_path.is_relative_to(WORKDIR):
        return f"Error: path escapes workspace: {main_file}"
    if not tex_path.exists():
        return f"Error: file not found: {main_file}"
    if tex_path.suffix.lower() != ".tex":
        return f"Error: not a .tex file: {main_file}"

    work_dir = tex_path.parent
    stem = tex_path.stem
    out_dir = (WORKDIR / output_dir).resolve() if output_dir else work_dir

    results: list[str] = []
    pdflatex_cmd = ["pdflatex", "-interaction=nonstopmode", "-output-directory", str(out_dir), tex_path.name]
    bibtex_cmd = ["bibtex", stem]

    # Step 1: pdflatex (initial)
    r1 = subprocess.run(pdflatex_cmd, cwd=work_dir, capture_output=True, text=True, timeout=120)
    results.append(_summarize_step("pdflatex #1", r1))

    # Step 2: bibtex (if .aux exists and has citations)
    aux_path = out_dir / f"{stem}.aux"
    if aux_path.exists() and "\\citation" in aux_path.read_text():
        r2 = subprocess.run(bibtex_cmd, cwd=str(out_dir), capture_output=True, text=True, timeout=60)
        results.append(_summarize_step("bibtex", r2))
    else:
        results.append("  bibtex: skipped (no citations)")

    # Step 3: pdflatex (resolve references)
    r3 = subprocess.run(pdflatex_cmd, cwd=work_dir, capture_output=True, text=True, timeout=120)
    results.append(_summarize_step("pdflatex #2", r3))

    # Step 4: pdflatex (final — resolve cross-refs)
    r4 = subprocess.run(pdflatex_cmd, cwd=work_dir, capture_output=True, text=True, timeout=120)
    results.append(_summarize_step("pdflatex #3", r4))

    # Extract errors/warnings from log
    log_path = out_dir / f"{stem}.log"
    log_summary = _parse_log(log_path) if log_path.exists() else ""

    header = f"📄 Compile: {main_file}\n" + "\n".join(results)
    if log_summary:
        header += f"\n\n--- Log Summary ---\n{log_summary}"
    return header[:MAX_TOOL_OUTPUT]


def _summarize_step(label: str, result: subprocess.CompletedProcess) -> str:
    """One-line summary of a compilation step."""
    out = (result.stdout + result.stderr).strip()
    if result.returncode == 0:
        # Extract "Output written on ..." line
        m = re.search(r"Output written on .*", out)
        if m:
            return f"  ✅ {label}: {m.group(0)}"
        return f"  ✅ {label}: OK"
    else:
        # Extract first error line
        errors = [l for l in out.splitlines() if l.startswith("!")]
        first = errors[0][:100] if errors else f"exit code {result.returncode}"
        return f"  ❌ {label}: {first}"


def _parse_log(log_path: Path) -> str:
    """Extract errors and warnings from a LaTeX log file."""
    try:
        text = log_path.read_text()
    except Exception:
        return ""

    lines: list[str] = []
    errors: list[str] = []
    warnings: list[str] = []

    for line in text.splitlines():
        if line.startswith("!"):
            errors.append(line[:120])
        elif "Warning" in line and ("LaTeX" in line or "Package" in line or "Citation" in line or "Reference" in line or "Label" in line):
            warnings.append(line[:120])

    # Count undefined references
    undef_cites = len(re.findall(r"Citation .* undefined", text))
    undef_refs = len(re.findall(r"Reference .* undefined", text))
    multi_labels = len(re.findall(r"multiply defined", text))

    if errors:
        lines.append(f"Errors ({len(errors)}):")
        for e in errors[:10]:
            lines.append(f"  {e}")
    if warnings:
        lines.append(f"Warnings ({len(warnings)}):")
        for w in warnings[:10]:
            lines.append(f"  {w}")

    counts = []
    if undef_cites:
        counts.append(f"{undef_cites} undefined citations")
    if undef_refs:
        counts.append(f"{undef_refs} undefined references")
    if multi_labels:
        counts.append(f"{multi_labels} multiply-defined labels")
    if counts:
        lines.insert(0, "⚠ " + ", ".join(counts))

    return "\n".join(lines) if lines else "✅ No errors or warnings."


# ---------------------------------------------------------------------------
# Stub handlers — replace with real implementations
# ---------------------------------------------------------------------------
def search_papers_stub(query: str, source: str = "arxiv", max_results: int = 10) -> str:
    """STUB — search academic databases for papers."""
    return f"[STUB] Would search {source} for: {query}\n" f"Max results: {max_results}\n" f"Integrate with arxiv API / Semantic Scholar / PubMed to enable."


def fetch_paper_stub(paper_id: str, source: str = "arxiv") -> str:
    """STUB — fetch paper metadata and abstract."""
    return f"[STUB] Would fetch paper {paper_id} from {source}\n" f"Integrate with relevant API to enable."


def extract_citation_stub(paper_id: str) -> str:
    """STUB — extract BibTeX citation for a paper."""
    return f"[STUB] Would extract BibTeX citation for {paper_id}\n" f"Integrate with DOI / arxiv API to enable."


def check_grammar_stub(text: str) -> str:
    """STUB — check grammar and writing style."""
    return f"[STUB] Would check grammar for text ({len(text)} chars)\n" f"Integrate with LanguageTool / Grammarly API to enable."


def manage_bib_stub(action: str, bib_file: str = "references.bib", entry: str = "") -> str:
    """STUB — manage .bib bibliography file."""
    return f"[STUB] Would {action} on {bib_file}\n" f"Implement bib-file parsing and deduplication."


# ---------------------------------------------------------------------------
# Tool Registry
# ---------------------------------------------------------------------------
def create_academic_tools() -> ToolRegistry:
    """Build a ToolRegistry with paper-writing-specific tools."""
    registry = ToolRegistry()

    registry.register(
        name="search_papers",
        description="Search academic databases (arXiv, Semantic Scholar, PubMed) for papers.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "source": {
                    "type": "string",
                    "enum": ["arxiv", "semantic_scholar", "pubmed", "dblp"],
                    "description": "Database to search",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of results",
                },
            },
            "required": ["query"],
        },
        handler=search_papers_stub,
    )

    registry.register(
        name="fetch_paper",
        description="Fetch paper metadata, abstract, and (if available) full text.",
        parameters={
            "type": "object",
            "properties": {
                "paper_id": {"type": "string", "description": "arXiv ID, DOI, or database ID"},
                "source": {"type": "string", "description": "Source database"},
            },
            "required": ["paper_id"],
        },
        handler=fetch_paper_stub,
    )

    registry.register(
        name="extract_citation",
        description="Extract BibTeX citation for a paper.",
        parameters={
            "type": "object",
            "properties": {
                "paper_id": {"type": "string", "description": "arXiv ID or DOI"},
            },
            "required": ["paper_id"],
        },
        handler=extract_citation_stub,
    )

    registry.register(
        name="compile_latex",
        description="Compile a LaTeX document (pdflatex → bibtex → pdflatex × 2). Returns errors/warnings from log.",
        parameters={
            "type": "object",
            "properties": {
                "main_file": {"type": "string", "description": "Path to main .tex file"},
                "output_dir": {"type": "string", "description": "Output directory"},
            },
            "required": ["main_file"],
        },
        handler=compile_latex,
    )

    registry.register(
        name="check_grammar",
        description="Check text for grammar, style, and clarity issues.",
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Text to check"},
            },
            "required": ["text"],
        },
        handler=check_grammar_stub,
    )

    registry.register(
        name="manage_bibliography",
        description="Add, remove, or deduplicate entries in a .bib file.",
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["add", "remove", "list", "deduplicate"],
                    "description": "Action to perform",
                },
                "bib_file": {"type": "string", "description": "Path to .bib file"},
                "entry": {"type": "string", "description": "BibTeX entry string (for add action)"},
            },
            "required": ["action"],
        },
        handler=manage_bib_stub,
    )

    return registry
