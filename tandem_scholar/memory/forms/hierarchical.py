"""
hierarchical.py — 分层摘要（论文 → 章节 → 要点）

基于 LLM 的多层论文摘要系统。对论文做三级摘要：
  Level 1: 论文整体摘要（1-2 句）
  Level 2: 章节摘要（每节 2-3 句）
  Level 3: 关键要点（3-5 个 bullet points）

摘要结果缓存在 .memory/hierarchical_cache.json 中，避免重复调用 LLM。

依赖：
  - LLM（通过 ModelRouter 的 cloud_client）
  - 论文 markdown 文件（paper_kg/paper_md/ 下）
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tandem_scholar.config import MEMORY_DIR

# ---------------------------------------------------------------------------
# LLM prompt templates
# ---------------------------------------------------------------------------
_SUMMARIZE_PAPER_PROMPT = """You are an academic paper analyst. Summarize the following paper in a structured JSON format.

## Paper Content
{paper_text}

## Instructions
Output ONLY a JSON object with this structure:
{{
  "title": "paper title",
  "level1_summary": "1-2 sentence overall summary of the paper's contribution",
  "sections": [
    {{
      "heading": "section name",
      "level2_summary": "2-3 sentence summary of this section",
      "key_points": ["bullet point 1", "bullet point 2", "bullet point 3"]
    }}
  ],
  "global_key_points": [
    "key takeaway 1",
    "key takeaway 2",
    "key takeaway 3"
  ]
}}

Rules:
- level1_summary: focus on the main contribution and novelty
- sections: cover major sections only (skip acknowledgments, references)
- key_points: extract concrete findings, numbers, or claims
- Keep summaries concise and factual. Do not invent information not in the paper.
- Output valid JSON only, no markdown code fences."""


class HierarchicalSummary:
    """
    论文分层摘要系统。

    Usage::

        hs = HierarchicalSummary()
        hs.summarize("2023__Agrawal 等__SARATHI...")
        result = hs.get_summary("2023__Agrawal 等__SARATHI...")
        all_summaries = hs.list_all()
    """

    def __init__(
        self,
        paper_md_dir: Path | None = None,
        cache_path: Path | None = None,
    ) -> None:
        self.paper_md_dir = paper_md_dir or Path("paper_kg/paper_md")
        self.cache_path = cache_path or MEMORY_DIR / "hierarchical_cache.json"
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, dict] = self._load_cache()
        self._llm_client = None  # lazy init

    # ------------------------------------------------------------------
    # Cache persistence
    # ------------------------------------------------------------------
    def _load_cache(self) -> dict:
        if self.cache_path.exists():
            try:
                return json.loads(self.cache_path.read_text())
            except json.JSONDecodeError:
                pass
        return {}

    def _save_cache(self) -> None:
        self.cache_path.write_text(json.dumps(self._cache, indent=2, ensure_ascii=False))

    # ------------------------------------------------------------------
    # LLM client (lazy)
    # ------------------------------------------------------------------
    def _get_llm(self):
        if self._llm_client is not None:
            return self._llm_client
        try:
            from tandem_scholar.core.model_router import ModelRouter

            router = ModelRouter()
            if router.cloud_client is None:
                raise RuntimeError("No cloud client available")
            self._llm_client = router.cloud_client
        except Exception:
            raise RuntimeError("Cannot initialize LLM client for hierarchical summarization. " "Ensure CLOUD_API_KEY and CLOUD_BASE_URL are set in .env.")
        return self._llm_client

    # ------------------------------------------------------------------
    # Paper discovery
    # ------------------------------------------------------------------
    def _find_paper_md(self, paper_id: str) -> Path | None:
        """在 paper_md_dir 中查找论文的 markdown 文件。"""
        # 精确匹配
        exact = self.paper_md_dir / paper_id
        if exact.is_dir():
            # 查找目录下的 .md 文件
            md_files = list(exact.glob("*.md"))
            if md_files:
                return md_files[0]

        # 模糊匹配
        for d in self.paper_md_dir.iterdir():
            if d.is_dir() and paper_id.lower() in d.name.lower():
                md_files = list(d.glob("*.md"))
                if md_files:
                    return md_files[0]

        return None

    def _read_paper_text(self, paper_id: str, max_chars: int = 12000) -> str:
        """读取论文 markdown 文本（截断以控制 token 消耗）。"""
        path = self._find_paper_md(paper_id)
        if path is None:
            raise FileNotFoundError(f"Paper not found: {paper_id}")

        text = path.read_text()

        # 移除参考文献后的内容以减少 token
        ref_match = re.search(r"\n(?:#+\s*)?[Rr]eferences?\s*\n", text)
        if ref_match:
            text = text[: ref_match.start()]

        # 截断
        if len(text) > max_chars:
            text = text[:max_chars] + "\n\n[Content truncated...]"

        return text

    # ------------------------------------------------------------------
    # 核心：LLM 摘要
    # ------------------------------------------------------------------
    def summarize(self, paper_id: str, force: bool = False) -> dict[str, Any]:
        """
        对论文生成分层摘要。如果缓存中已有且 force=False，直接返回缓存。

        Parameters
        ----------
        paper_id : str
            论文标识符（对应 paper_md 下的目录名）。
        force : bool
            是否强制重新生成（忽略缓存）。

        Returns
        -------
        dict
            分层摘要结构。
        """
        # 检查缓存
        if not force and paper_id in self._cache:
            cached = self._cache[paper_id]
            if "error" not in cached:
                return cached

        # 读取论文
        try:
            paper_text = self._read_paper_text(paper_id)
        except FileNotFoundError as e:
            err = {"error": str(e), "paper_id": paper_id}
            self._cache[paper_id] = err
            self._save_cache()
            return err
        except Exception as e:
            err = {"error": f"Read error: {e}", "paper_id": paper_id}
            return err

        # 调用 LLM
        try:
            client = self._get_llm()
            from tandem_scholar.config import CLOUD_MODEL

            prompt = _SUMMARIZE_PAPER_PROMPT.format(paper_text=paper_text)

            response = client.chat.completions.create(
                model=CLOUD_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=2000,
            )

            raw = response.choices[0].message.content.strip()

            # 清理可能的 markdown 代码块标记
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)

            result = json.loads(raw)
            result["paper_id"] = paper_id
            result["summarized_at"] = datetime.now(timezone.utc).isoformat()

            # 写入缓存
            self._cache[paper_id] = result
            self._save_cache()

            return result

        except json.JSONDecodeError as e:
            err = {
                "error": f"LLM returned invalid JSON: {e}",
                "raw_response": raw[:500] if "raw" in dir() else "",
                "paper_id": paper_id,
            }
            self._cache[paper_id] = err
            self._save_cache()
            return err
        except Exception as e:
            err = {"error": f"Summarization failed: {e}", "paper_id": paper_id}
            return err

    # ------------------------------------------------------------------
    # 批量摘要
    # ------------------------------------------------------------------
    def summarize_all(self, force: bool = False) -> dict[str, Any]:
        """
        对 paper_md_dir 下所有论文生成摘要。

        Returns
        -------
        dict
            {"total": N, "succeeded": N, "failed": N, "results": {...}}
        """
        paper_ids = []
        if self.paper_md_dir.exists():
            for d in self.paper_md_dir.iterdir():
                if d.is_dir() and list(d.glob("*.md")):
                    paper_ids.append(d.name)

        results = {}
        succeeded = 0
        failed = 0

        for pid in paper_ids:
            r = self.summarize(pid, force=force)
            results[pid] = r
            if "error" in r:
                failed += 1
            else:
                succeeded += 1

        return {
            "total": len(paper_ids),
            "succeeded": succeeded,
            "failed": failed,
            "results": results,
        }

    # ------------------------------------------------------------------
    # 查询接口
    # ------------------------------------------------------------------
    def get_summary(self, paper_id: str) -> dict[str, Any]:
        """
        获取已缓存的摘要。如果未缓存，返回提示信息。
        """
        if paper_id in self._cache:
            return self._cache[paper_id]
        return {
            "paper_id": paper_id,
            "status": "not_summarized",
            "hint": f"Call summarize('{paper_id}') first.",
        }

    def list_all(self) -> list[dict]:
        """列出所有已缓存摘要的概览。"""
        result = []
        for pid, data in self._cache.items():
            entry = {
                "paper_id": pid,
                "title": data.get("title", "?"),
                "status": "error" if "error" in data else "cached",
            }
            if "level1_summary" in data:
                entry["summary"] = data["level1_summary"][:200]
            if "summarized_at" in data:
                entry["summarized_at"] = data["summarized_at"][:19]
            result.append(entry)
        return result

    def search_key_points(self, query: str) -> list[dict]:
        """
        在所有论文的关键要点中做简单的关键词搜索。
        用于快速定位包含特定主题的论文。
        """
        results = []
        q_lower = query.lower()
        for pid, data in self._cache.items():
            if "error" in data:
                continue
            # 搜索 global_key_points
            matched_points = []
            for pt in data.get("global_key_points", []):
                if q_lower in pt.lower():
                    matched_points.append(pt)
            # 搜索各 section 的 key_points
            for sec in data.get("sections", []):
                for pt in sec.get("key_points", []):
                    if q_lower in pt.lower():
                        matched_points.append(f"[{sec.get('heading', '?')}] {pt}")

            if matched_points:
                results.append(
                    {
                        "paper_id": pid,
                        "title": data.get("title", "?"),
                        "matched_points": matched_points[:5],
                    }
                )
        return results

    # ------------------------------------------------------------------
    # System-prompt injection
    # ------------------------------------------------------------------
    def context_section(self, max_papers: int = 10) -> str:
        """
        返回论文摘要的精简文本，用于注入 system prompt。
        让 Agent 知道已有哪些论文及其要点。
        """
        if not self._cache:
            return ""

        lines = ["## Paper Summaries (Hierarchical)"]

        for i, (pid, data) in enumerate(self._cache.items()):
            if i >= max_papers:
                lines.append(f"\n*... and {len(self._cache) - max_papers} more*")
                break
            if "error" in data:
                continue

            title = data.get("title", pid)
            l1 = data.get("level1_summary", "")
            lines.append(f"\n### {title}")
            if l1:
                lines.append(f"  {l1[:300]}")

        return "\n".join(lines) if len(lines) > 1 else ""

    @property
    def count(self) -> int:
        """已缓存摘要数。"""
        return len(self._cache)
