"""
Manuscript-Aware Memory — structured cache of tex/bib state.

Parses manuscript .tex and .bib files to build a compact structured
representation, injected into the system prompt to reduce read_file calls.

Memory structure (stored as .memory/manuscript_state.json):
    {
      "tex_files": {
        "manuscript.tex": {
          "abstract": "...",
          "sections": [{"title": "...", "line_start": N, "line_end": N, "word_count": N}],
          "figures": [{"label": "...", "caption_summary": "..."}],
          "tables": [{"label": "...", "caption_summary": "..."}],
          "algorithms": [{"label": "...", "caption": "..."}]
        }
      },
      "bibliography": {
        "bib_file": "ref.bib",
        "total_entries": N,
        "cited_keys": ["key1", ...],
        "missing_citations": ["key_missing", ...],
        "unused_entries": ["key_unused", ...]
      },
      "last_updated": "ISO timestamp"
    }
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from tandem_scholar.config import MEMORY_DIR, WORKDIR


class ManuscriptMemory:
    """
    Parse and cache manuscript structure to reduce read_file frequency.

    Usage::

        mm = ManuscriptMemory()
        mm.refresh()                       # scan tex + bib
        ctx = mm.context_section()          # compact text for system prompt
        mm.on_file_write("manuscript.tex")  # auto-refresh after edits
    """

    def __init__(self, workdir: Path | None = None) -> None:
        self.workdir = workdir or WORKDIR
        self.memory_dir = self.workdir / ".memory"
        self.state_path = self.memory_dir / "manuscript_state.json"
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.state: dict = self._load()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def _load(self) -> dict:
        if self.state_path.exists():
            try:
                return json.loads(self.state_path.read_text())
            except json.JSONDecodeError:
                pass
        return {"tex_files": {}, "bibliography": {}, "last_updated": ""}

    def _save(self) -> None:
        self.state_path.write_text(json.dumps(self.state, indent=2, ensure_ascii=False))

    # ------------------------------------------------------------------
    # Main refresh — scan all tex and bib
    # ------------------------------------------------------------------
    def refresh(self) -> str:
        """Re-scan all .tex and .bib files, update memory, return summary."""
        self.state["tex_files"] = {}
        for tex_path in self.workdir.glob("**/*.tex"):
            rel = str(tex_path.relative_to(self.workdir))
            self.state["tex_files"][rel] = self._parse_tex(tex_path)

        self.state["bibliography"] = self._parse_bib()

        self.state["last_updated"] = datetime.now(timezone.utc).isoformat()
        self._save()
        return self._format_summary()

    def on_file_write(self, path: str) -> None:
        """Called after write_file/edit_file. Auto-refresh if tex/bib."""
        p = Path(path)
        suffix = p.suffix.lower()
        if suffix in (".tex", ".bib"):
            self.refresh()

    # ------------------------------------------------------------------
    # Context section for system prompt
    # ------------------------------------------------------------------
    def context_section(self) -> str:
        """Return a compact text block for system-prompt injection."""
        return self._format_summary()

    # ------------------------------------------------------------------
    # TeX parsing
    # ------------------------------------------------------------------
    def _parse_tex(self, path: Path) -> dict:
        try:
            text = path.read_text()
        except Exception:
            return {"error": f"Could not read {path}"}

        lines = text.splitlines()
        result: dict = {
            "title": "",
            "title_line": 0,
            "abstract": "",
            "abstract_line": 0,
            "sections": [],
            "figures": [],
            "tables": [],
            "algorithms": [],
        }

        # -- Title --
        # 匹配 \title{...} 或 \title[短标题]{...}
        # 使用 (?:[^{}]|\{[^{}]*\})* 支持一层大括号嵌套，防止遇到 \textbf{标题} 时提前闭合
        title_match = re.search(r"\\title(?:\[[^\]]*\])?\s*\{((?:[^{}]|\{[^{}]*\})*)\}", text, re.DOTALL)
        if title_match:
            raw_title = title_match.group(1).strip()
            result["title"] = " ".join(raw_title.split())
            result["title_line"] = text[: title_match.start()].count("\n") + 1

        # -- Abstract --
        abstract = _extract_env(text, "abstract")
        if abstract:
            result["abstract"] = " ".join(abstract.split())
            # Find line number of \begin{abstract}
            abs_match = re.search(r"\\begin\{abstract\*?\}", text)
            if abs_match:
                result["abstract_line"] = text[: abs_match.start()].count("\n") + 1

        # -- Sections --
        section_pattern = re.compile(r"\\(section|subsection|subsubsection)\*?\{(.+?)\}", re.DOTALL)
        for m in section_pattern.finditer(text):
            title = m.group(2).strip()
            line_start = text[: m.start()].count("\n") + 1
            # approximate word count: from this section to next section or end
            rest = text[m.end() :]
            next_sec = section_pattern.search(rest)
            section_body = rest[: next_sec.start()] if next_sec else rest
            wc = len(section_body.split())
            result["sections"].append(
                {
                    "level": m.group(1),
                    "title": title,
                    "line_start": line_start,
                    "word_count": wc,
                }
            )

        # -- Figures --
        for cap, lab in _extract_floats(text, "figure"):
            result["figures"].append({"label": lab, "caption_summary": _summarize(cap)})

        # -- Tables --
        for cap, lab in _extract_floats(text, "table"):
            result["tables"].append({"label": lab, "caption_summary": _summarize(cap)})

        # -- Algorithms --
        for body in _extract_envs(text, "algorithm"):
            cap = _extract_caption(body)
            lab = _extract_label(body)
            result["algorithms"].append({"label": lab or "", "caption": cap or ""})

        return result

    # ------------------------------------------------------------------
    # Bib parsing
    # ------------------------------------------------------------------
    def _parse_bib(self) -> dict:
        result: dict = {
            "bib_file": "",
            "total_entries": 0,
            "cited_keys": [],
            "missing_citations": [],
            "unused_entries": [],
        }

        # Find bib file(s)
        bib_files = list(self.workdir.glob("**/*.bib"))
        if not bib_files:
            return result

        bib_path = bib_files[0]
        result["bib_file"] = str(bib_path.relative_to(self.workdir))

        try:
            bib_text = bib_path.read_text()
        except Exception:
            return result

        # Extract entry keys from bib
        bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib_text))
        result["total_entries"] = len(bib_keys)

        # Extract cited keys from all tex files
        cited_keys: set[str] = set()
        for tex_path in self.workdir.glob("**/*.tex"):
            try:
                tex_text = tex_path.read_text()
            except Exception:
                continue
            cited_keys.update(re.findall(r"\\cite\{([^}]+)\}", tex_text))
            cited_keys.update(re.findall(r"\\citep\{([^}]+)\}", tex_text))
            cited_keys.update(re.findall(r"\\citet\{([^}]+)\}", tex_text))

        # Flatten comma-separated multi-citations
        flat_cited: set[str] = set()
        for ck in cited_keys:
            for k in ck.split(","):
                k = k.strip()
                if k:
                    flat_cited.add(k)

        result["cited_keys"] = sorted(flat_cited)
        result["missing_citations"] = sorted(flat_cited - bib_keys)
        result["unused_entries"] = sorted(bib_keys - flat_cited)

        return result

    # ------------------------------------------------------------------
    # Format for system prompt / display
    # ------------------------------------------------------------------
    def _format_summary(self) -> str:
        parts = ["## Manuscript Memory"]

        for fname, info in self.state.get("tex_files", {}).items():
            parts.append(f"\n### `{fname}`")

            if info.get("title"):
                tl = info.get("title_line", 0)
                parts.append(f"\n**Title** (L{tl}): {info['title']}")

            if info.get("abstract"):
                al = info.get("abstract_line", 0)
                parts.append(f"\n**Abstract** (L{al}): {info['abstract']}")

            secs = info.get("sections", [])
            if secs:
                parts.append("\n**Sections**:")
                for s in secs:
                    indent = "  " * ({"section": 0, "subsection": 1, "subsubsection": 2}.get(s["level"], 0))
                    parts.append(f"  {indent}- {s['title']} (L{s['line_start']}, ~{s['word_count']}w)")

            figs = info.get("figures", [])
            if figs:
                parts.append(f"\n**Figures ({len(figs)})**:")
                for f in figs:
                    parts.append(f"  - \\label{{{f['label']}}}: {f['caption_summary']}")

            tabs = info.get("tables", [])
            if tabs:
                parts.append(f"\n**Tables ({len(tabs)})**:")
                for t in tabs:
                    parts.append(f"  - \\label{{{t['label']}}}: {t['caption_summary']}")

            algs = info.get("algorithms", [])
            if algs:
                parts.append(f"\n**Algorithms ({len(algs)})**:")
                for a in algs:
                    parts.append(f"  - \\label{{{a['label']}}}: {a['caption']}")

        bib = self.state.get("bibliography", {})
        if bib.get("bib_file"):
            parts.append(f"\n### Bibliography (`{bib['bib_file']}`)")
            parts.append(f"  Entries: {bib['total_entries']}  |  Cited: {len(bib.get('cited_keys', []))}")
            missing = bib.get("missing_citations", [])
            if missing:
                parts.append(f"  ⚠ Missing: {', '.join(missing[:20])}")
            unused = bib.get("unused_entries", [])
            if unused:
                parts.append(f"  Unused: {', '.join(unused[:10])}")

        updated = self.state.get("last_updated", "")
        if updated:
            parts.append(f"\n*Last updated: {updated[:19]}*")

        return "\n".join(parts)


# ---------------------------------------------------------------------------
# LaTeX parsing helpers
# ---------------------------------------------------------------------------
def _extract_env(text: str, env_name: str) -> str:
    """Extract body of first \\begin{env} or \\begin{env*} ... \\end{env}."""
    pattern = re.compile(rf"\\begin\{{{env_name}\*?\}}(.*?)\\end\{{{env_name}\*?\}}", re.DOTALL)
    m = pattern.search(text)
    return m.group(1).strip() if m else ""


def _extract_envs(text: str, env_name: str) -> list[str]:
    """Extract all bodies of \\begin{env}...\\end{env} (including starred)."""
    pattern = re.compile(rf"\\begin\{{{env_name}\*?\}}(.*?)\\end\{{{env_name}\*?\}}", re.DOTALL)
    return [m.group(1).strip() for m in pattern.finditer(text)]


def _extract_caption(text: str) -> str:
    m = re.search(r"\\caption\{([^}]*)\}", text)
    return m.group(1).strip() if m else ""


def _extract_label(text: str) -> str:
    m = re.search(r"\\label\{([^}]*)\}", text)
    return m.group(1).strip() if m else ""


def _extract_floats(text: str, env_name: str) -> list[tuple[str, str]]:
    """Extract (caption, label) pairs from figure/table environments."""
    results = []
    for body in _extract_envs(text, env_name):
        cap = _extract_caption(body)
        lab = _extract_label(body)
        if cap or lab:
            results.append((cap, lab))
    return results


def _summarize(text: str, max_len: int = 80) -> str:
    """Short summary of a caption."""
    s = " ".join(text.split())
    return s[:max_len] + "…" if len(s) > max_len else s
