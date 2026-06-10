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
    """One-line summary of a compilation step with better error extraction."""
    out = (result.stdout + result.stderr).strip()
    if result.returncode == 0:
        # Extract "Output written on ..." line
        m = re.search(r"Output written on .*", out)
        if m:
            return f"  ✅ {label}: {m.group(0)}"
        return f"  ✅ {label}: OK"
    else:
        # Try multiple error patterns
        # Pattern 1: Classic LaTeX error with "!"
        bang_errors = [l.strip() for l in out.splitlines() if l.startswith("!")]
        if bang_errors:
            return f"  ❌ {label}: {bang_errors[0][:150]}"
        # Pattern 2: "Error:" lines (package errors)
        err_lines = [l.strip() for l in out.splitlines() if "error:" in l.lower() or "fatal" in l.lower()]
        if err_lines:
            return f"  ❌ {label}: {err_lines[0][:150]}"
        # Pattern 3: Fallback — show last meaningful line
        nonempty = [l.strip() for l in out.splitlines() if l.strip()]
        last = nonempty[-1][:150] if nonempty else f"exit code {result.returncode}"
        return f"  ❌ {label}: {last}"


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
# arXiv API helpers
# ---------------------------------------------------------------------------
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET

ARXIV_API_BASE = "http://export.arxiv.org/api/query"


def _normalize_arxiv_id(arxiv_id: str) -> str:
    """Strip URL prefixes, .pdf suffix, and whitespace from an arXiv ID.

    Accepts: "2305.14135", "2305.14135v3",
             "https://arxiv.org/abs/2305.14135",
             "https://arxiv.org/pdf/2305.14135.pdf"
    Returns: clean ID string (e.g. "2305.14135").
    """
    for prefix in ("https://arxiv.org/abs/", "http://arxiv.org/abs/", "https://arxiv.org/pdf/", "http://arxiv.org/pdf/"):
        arxiv_id = arxiv_id.replace(prefix, "")
    return arxiv_id.replace(".pdf", "").strip()


def _arxiv_search(query: str, max_results: int = 10) -> list[dict]:
    """Query the arXiv API and return a list of paper dicts."""
    params = urllib.parse.urlencode(
        {
            "search_query": f"all:{query}",
            "start": 0,
            "max_results": max_results,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
    )
    url = f"{ARXIV_API_BASE}?{params}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "TandemScholar/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
    except Exception as exc:
        return [{"error": f"arXiv API request failed: {exc}"}]

    ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
    root = ET.fromstring(raw)
    papers = []
    for entry in root.findall("atom:entry", ns):
        arxiv_id = entry.find("atom:id", ns).text.split("/abs/")[-1]
        title = " ".join((entry.find("atom:title", ns).text or "").split())
        abstract = " ".join((entry.find("atom:summary", ns).text or "").split())
        published = entry.find("atom:published", ns).text[:10] if entry.find("atom:published", ns) is not None else ""
        authors = [a.find("atom:name", ns).text for a in entry.findall("atom:author", ns)]
        papers.append(
            {
                "arxiv_id": arxiv_id,
                "title": title,
                "authors": authors,
                "published": published,
                "abstract": abstract[:1000],
            }
        )
    return papers


def _arxiv_fetch(arxiv_id: str) -> dict | None:
    """Fetch a single paper by arXiv ID."""
    arxiv_id = _normalize_arxiv_id(arxiv_id)
    if not arxiv_id:
        return None
    params = urllib.parse.urlencode({"id_list": arxiv_id})
    url = f"{ARXIV_API_BASE}?{params}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "TandemScholar/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
    except Exception:
        return None
    ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
    root = ET.fromstring(raw)
    entry = root.find("atom:entry", ns)
    if entry is None:
        return None
    title = " ".join((entry.find("atom:title", ns).text or "").split())
    abstract = " ".join((entry.find("atom:summary", ns).text or "").split())
    published = entry.find("atom:published", ns).text[:10] if entry.find("atom:published", ns) is not None else ""
    authors = [a.find("atom:name", ns).text for a in entry.findall("atom:author", ns)]
    return {"arxiv_id": arxiv_id, "title": title, "authors": authors, "published": published, "abstract": abstract}


# ---------------------------------------------------------------------------
# Real handlers (replacing STUBs)
# ---------------------------------------------------------------------------
def search_papers_real(query: str, source: str = "arxiv", max_results: int = 10) -> str:
    """Search academic databases for papers. Supports arxiv (real), others return guidance."""
    if source != "arxiv":
        return f"Search for '{query}' on {source}: arXiv is the only backend currently supported. Install additional APIs for Semantic Scholar / PubMed."
    max_results = min(max_results, 20)
    papers = _arxiv_search(query, max_results)
    if not papers:
        return f"No results found on arXiv for: {query}"
    if "error" in papers[0]:
        return papers[0]["error"]
    lines = [f"📚 arXiv search results for: {query} ({len(papers)} found)", ""]
    for i, p in enumerate(papers, 1):
        authors_short = ", ".join(p["authors"][:3])
        if len(p["authors"]) > 3:
            authors_short += " et al."
        lines.append(f"[{i}] {p['title']}")
        lines.append(f"    arxiv:{p['arxiv_id']} | {p['published']} | {authors_short}")
        lines.append(f"    {p['abstract'][:300]}..." if len(p.get("abstract", "")) > 300 else f"    {p['abstract']}")
        lines.append("")
    return "\n".join(lines)[:MAX_TOOL_OUTPUT]


def get_paper_real(paper_id: str, format: str = "metadata", source: str = "arxiv") -> str:
    """Get paper information from arXiv.

    Parameters
    ----------
    paper_id : str
        arXiv ID (e.g. '2305.14135'). Accepts full URLs.
    format : str
        Output format: 'metadata' (default), 'bibtex', or 'abstract'.
    source : str
        Data source (only 'arxiv' supported currently).
    """
    if source != "arxiv":
        return f"Fetching from {source} is not yet supported. Only arXiv is available."

    paper = _arxiv_fetch(paper_id)
    if paper is None:
        return f"Paper not found on arXiv: {paper_id}"

    if format == "bibtex":
        first_author_last = paper["authors"][0].split()[-1] if paper["authors"] else "Unknown"
        year = paper["published"][:4]
        cite_key = f"{first_author_last}{year}_{paper['arxiv_id'].replace('.', '')}"
        authors_bib = " and ".join(paper["authors"])
        return (
            f"@article{{{cite_key},\n"
            f"  author = {{{authors_bib}}},\n"
            f"  title = {{{{{paper['title']}}}}},\n"
            f"  journal = {{arXiv preprint}},\n"
            f"  year = {{{year}}},\n"
            f"  eprint = {{{paper['arxiv_id']}}},\n"
            f"  archivePrefix = {{arXiv}},\n"
            f"}}"
        )

    if format == "abstract":
        return paper["abstract"]

    # Default: full metadata
    authors = ", ".join(paper["authors"])
    return (
        f"📄 {paper['title']}\n"
        f"   arXiv ID: {paper['arxiv_id']}\n"
        f"   Published: {paper['published']}\n"
        f"   Authors: {authors}\n"
        f"   URL: https://arxiv.org/abs/{paper['arxiv_id']}\n"
        f"\n--- Abstract ---\n{paper['abstract']}"
    )[:MAX_TOOL_OUTPUT]


def check_grammar_real(text: str) -> str:
    """Check grammar and writing style using LanguageTool."""
    try:
        import language_tool_python

        tool = language_tool_python.LanguageTool("en-US")
        matches = tool.check(text)
        if not matches:
            return "✅ No grammar issues found."
        lines = [f"📝 Found {len(matches)} issue(s):", ""]
        for m in matches[:15]:
            ctx = m.context[:80]
            lines.append(f"  - {m.message}")
            lines.append(f"    Context: ...{ctx}...")
            if m.replacements:
                lines.append(f"    Suggestions: {', '.join(m.replacements[:3])}")
            lines.append("")
        return "\n".join(lines)[:MAX_TOOL_OUTPUT]
    except ImportError:
        return "LanguageTool is not installed. Run:\n" "  pip install language-tool-python\n" "Then try again."


def manage_bib_real(action: str, bib_file: str = "references.bib", entry: str = "") -> str:
    """Manage a .bib bibliography file: add, remove, list, or deduplicate entries."""
    bib_path = (WORKDIR / bib_file).resolve()
    if not bib_path.is_relative_to(WORKDIR):
        return f"Error: path escapes workspace: {bib_file}"

    if action == "list":
        if not bib_path.exists():
            return f"Bib file not found: {bib_file}"
        text = bib_path.read_text()
        keys = re.findall(r"@\w+\{([^,]+),", text)
        if not keys:
            return "No entries found."
        return f"📚 {bib_file}: {len(keys)} entries\n" + "\n".join(f"  - {k}" for k in keys)

    if action == "add":
        if not entry.strip():
            return "Error: 'entry' is required for 'add' action."
        if not bib_path.exists():
            bib_path.write_text(entry.strip() + "\n")
            return f"Created {bib_file} with 1 entry."
        existing = bib_path.read_text()
        if entry.strip() in existing:
            return f"Entry already exists in {bib_file}."
        bib_path.write_text(existing.rstrip() + "\n\n" + entry.strip() + "\n")
        return f"Added entry to {bib_file}."

    if action == "remove":
        if not entry.strip():
            return "Error: 'entry' (citation key) is required for 'remove' action."
        if not bib_path.exists():
            return f"Bib file not found: {bib_file}"
        text = bib_path.read_text()
        pattern = re.compile(rf"@\w+\{{\s*{re.escape(entry)}\s*,.+?(?=@\w+\{{|\Z)", re.DOTALL)
        new_text = pattern.sub("", text, count=1)
        new_text = re.sub(r"\n{3,}", "\n\n", new_text).strip() + "\n"
        bib_path.write_text(new_text)
        return f"Removed entry '{entry}' from {bib_file}."

    if action == "deduplicate":
        if not bib_path.exists():
            return f"Bib file not found: {bib_file}"
        text = bib_path.read_text()
        entries = re.findall(r"(@\w+\{[^@]+)", text, re.DOTALL)
        seen_keys = set()
        unique = []
        removed = 0
        for e in entries:
            key_match = re.match(r"@\w+\{([^,]+),", e)
            if key_match:
                key = key_match.group(1)
                if key in seen_keys:
                    removed += 1
                    continue
                seen_keys.add(key)
            unique.append(e.strip())
        bib_path.write_text("\n\n".join(unique) + "\n")
        return f"Deduplicated {bib_file}: removed {removed} duplicate(s), {len(unique)} unique entries."

    return f"Error: Unknown action '{action}'. Valid: add, remove, list, deduplicate."


# ---------------------------------------------------------------------------
# arXiv PDF download
# ---------------------------------------------------------------------------


def download_paper_real(arxiv_id: str, output_dir: str = "paper_pdf") -> str:
    """
    Download a paper PDF from arXiv and save locally.

    Parameters
    ----------
    arxiv_id : str
        arXiv ID (e.g., "2305.14135" or "2305.14135v3").
        Accepts full URLs like "https://arxiv.org/abs/2305.14135" as well.
    output_dir : str
        Subdirectory under workspace root to save the PDF.
        Defaults to "paper_pdf/".

    Returns
    -------
    str
        Path to the downloaded PDF, or an error message.
    """
    # Normalize arXiv ID
    arxiv_id = _normalize_arxiv_id(arxiv_id)

    if not arxiv_id:
        return "Error: Empty arXiv ID."

    out_dir = (WORKDIR / output_dir).resolve()
    if not out_dir.is_relative_to(WORKDIR):
        return f"Error: output_dir escapes workspace: {output_dir}"
    out_dir.mkdir(parents=True, exist_ok=True)

    pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    pdf_path = out_dir / f"{arxiv_id}.pdf"

    # Skip if already downloaded
    if pdf_path.exists():
        return f"✅ Already downloaded: {pdf_path}"

    try:
        req = urllib.request.Request(pdf_url, headers={"User-Agent": "TandemScholar/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = resp.read()
        pdf_path.write_bytes(data)
        size_kb = len(data) / 1024
        return f"✅ Downloaded: {pdf_path} ({size_kb:.0f} KB)"
    except urllib.error.HTTPError as exc:
        return f"Error: arXiv PDF download failed (HTTP {exc.code}): {arxiv_id}"
    except urllib.error.URLError as exc:
        return f"Error: arXiv unreachable: {exc.reason}"
    except Exception as exc:
        return f"Error: download failed: {exc}"


# ---------------------------------------------------------------------------
# Tool Registry
# ---------------------------------------------------------------------------
def create_academic_tools() -> ToolRegistry:
    """Build a ToolRegistry with paper-writing-specific tools."""
    registry = ToolRegistry()

    registry.register(
        name="search_papers",
        description="Search academic databases (arXiv) for papers.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "source": {
                    "type": "string",
                    "enum": [
                        "arxiv",
                    ],
                    "description": ("Database to search. Currently only arXiv is supported. " "TODO: add Semantic Scholar, DBLP, PubMed backends."),
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of results",
                },
            },
            "required": ["query"],
        },
        handler=search_papers_real,
    )

    registry.register(
        name="get_paper",
        description=("Fetch paper information from arXiv. " "Supports multiple output formats: 'metadata' (full info), 'bibtex' (BibTeX citation), " "or 'abstract' (plain abstract only)."),
        parameters={
            "type": "object",
            "properties": {
                "paper_id": {"type": "string", "description": "arXiv ID (e.g. '2305.14135'). Accepts full URLs."},
                "format": {
                    "type": "string",
                    "enum": ["metadata", "bibtex", "abstract"],
                    "description": "Output format (default: 'metadata')",
                },
                "source": {
                    "type": "string",
                    "description": "Data source. Only 'arxiv' supported currently.",
                },
            },
            "required": ["paper_id"],
        },
        handler=get_paper_real,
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
        handler=check_grammar_real,
    )

    registry.register(
        name="manage_bibliography",
        description="Add, remove, list, or deduplicate entries in a .bib file.",
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["add", "remove", "list", "deduplicate"],
                    "description": "Action to perform",
                },
                "bib_file": {"type": "string", "description": "Path to .bib file"},
                "entry": {"type": "string", "description": "BibTeX entry string (for add) or citation key (for remove)"},
            },
            "required": ["action"],
        },
        handler=manage_bib_real,
    )

    registry.register(
        name="download_paper",
        description="Download a paper PDF from arXiv to the local paper_pdf/ directory.",
        parameters={
            "type": "object",
            "properties": {
                "arxiv_id": {
                    "type": "string",
                    "description": "arXiv ID (e.g., '2305.14135'). Accepts full arXiv URLs as well.",
                },
                "output_dir": {
                    "type": "string",
                    "description": "Subdirectory to save the PDF (default: 'paper_pdf')",
                },
            },
            "required": ["arxiv_id"],
        },
        handler=download_paper_real,
    )

    return registry
