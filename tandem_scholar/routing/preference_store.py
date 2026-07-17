"""
PreferenceStore — 路由偏好数据收集与引导标注。

用于 Phase 2 专用路由模型的训练数据管线：

    1. 运行时收集 (prompt, decision, outcome) 三元组 → JSONL
    2. 冷启动：用 LLMJudgeRouter 批量标注历史/种子 prompt
    3. 导出训练集供 BertTrainer 使用

数据格式（每行一条 JSON）::

    {
        "prompt": "帮我写一段摘要",
        "label": 1,            // 0=local, 1=cloud
        "source": "llm_judge", // keyword | llm_judge | user_accept | user_regenerate
        "confidence": 0.85,
        "timestamp": "2026-07-16T10:30:00"
    }
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from tandem_scholar.config import LOGS_DIR

# 默认存放路径
DEFAULT_PREFERENCE_PATH = LOGS_DIR / "routing_preferences.jsonl"


class PreferenceStore:
    """线程安全的路由偏好存储。

    Usage::

        store = PreferenceStore()
        store.record(
            prompt="帮我写摘要",
            label=1,  # cloud
            source="llm_judge",
            confidence=0.85,
        )
        # 导出训练数据
        data = store.export_training_data()
    """

    def __init__(self, path: Optional[Path] = None) -> None:
        self._path = Path(path) if path else DEFAULT_PREFERENCE_PATH
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        # 确保文件存在
        if not self._path.exists():
            self._path.write_text("", encoding="utf-8")

    # ------------------------------------------------------------------
    def record(
        self,
        prompt: str,
        label: int,
        source: str = "unknown",
        confidence: float = 0.5,
    ) -> None:
        """追加一条偏好记录。

        Args:
            prompt: 用户原始消息
            label: 0=local, 1=cloud
            source: 标签来源 (keyword/llm_judge/user_accept/user_regenerate/bootstrap)
            confidence: 该标签的置信度 [0, 1]
        """
        record = {
            "prompt": prompt,
            "label": int(label),
            "source": source,
            "confidence": round(float(confidence), 4),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        with self._lock:
            with open(self._path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------
    def record_decision_outcome(
        self,
        prompt: str,
        routed_provider: str,  # "cloud" | "local"
        was_accepted: bool,
        was_regenerated: bool = False,
        regenerated_provider: str = "",
    ) -> None:
        """从路由决策 + 用户行为推断偏好标签。

        隐式信号规则：
        - 用户接受（无编辑/无重新生成） → label = routed_provider
        - 用户重新生成到另一 provider → label = 新 provider
        - 用户重新生成到同一 provider → 不记录（无信息增益）
        """
        if was_regenerated and regenerated_provider:
            if regenerated_provider != routed_provider:
                # 用户切到另一个模型 → 原路由错了
                label = 1 if regenerated_provider == "cloud" else 0
                source = "user_regenerate"
                confidence = 0.9
            else:
                # 同模型重新生成 → 信息量不足，跳过
                return
        elif was_accepted:
            label = 1 if routed_provider == "cloud" else 0
            source = "user_accept"
            confidence = 0.7
        else:
            # 没有明确信号 → 跳过
            return

        self.record(prompt=prompt, label=label, source=source, confidence=confidence)

    # ------------------------------------------------------------------
    def export_training_data(self) -> list[dict]:
        """导出所有已标注数据，返回 (prompt, label) 列表。"""
        records: list[dict] = []
        with self._lock:
            if not self._path.exists():
                return records
            for line in self._path.read_text(encoding="utf-8").strip().split("\n"):
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    records.append({"prompt": rec["prompt"], "label": rec["label"]})
                except (json.JSONDecodeError, KeyError):
                    continue
        return records

    # ------------------------------------------------------------------
    def count(self) -> dict[str, int]:
        """统计各来源标签数量。"""
        counts: dict[str, int] = {}
        with self._lock:
            if not self._path.exists():
                return counts
            for line in self._path.read_text(encoding="utf-8").strip().split("\n"):
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    src = rec.get("source", "unknown")
                    counts[src] = counts.get(src, 0) + 1
                except json.JSONDecodeError:
                    continue
        return counts

    # ------------------------------------------------------------------
    def bootstrap_from_prompts(
        self,
        prompts: list[str],
        label_fn,
        source: str = "bootstrap",
    ) -> int:
        """批量标注种子 prompt（冷启动引导）。

        Args:
            prompts: 种子 prompt 列表
            label_fn: callable(prompt) -> (label: int, confidence: float)
            source: 标注来源标记

        Returns:
            成功标注的数量
        """
        count = 0
        for prompt in prompts:
            try:
                label, confidence = label_fn(prompt)
                self.record(
                    prompt=prompt,
                    label=label,
                    source=source,
                    confidence=confidence,
                )
                count += 1
            except Exception:
                continue
        return count

    # ------------------------------------------------------------------
    @property
    def path(self) -> Path:
        return self._path
