"""
config.py — 评估专用配置（继承主 config.py 的路径与模型常量）。

评估参数集中于此，便于用户手动调参重跑（阶段 5 优化入口）。
"""

from __future__ import annotations

from pathlib import Path

from tandem_scholar.config import (
    CLOUD_API_KEY,
    CLOUD_BASE_URL,
    CLOUD_MODEL,
    EMBEDDING_MODEL_NAME,
    PROJECT_ROOT,
    RRF_CANDIDATE_POOL,
    WORKDIR,
)

# ---------------------------------------------------------------------------
# 评估数据与报告路径
# ---------------------------------------------------------------------------
EVAL_DIR = Path(__file__).resolve().parent
DATASET_DIR = EVAL_DIR / "dataset"
REPORTS_DIR = EVAL_DIR / "reports"

QUESTIONS_FILE = DATASET_DIR / "questions.jsonl"  # 50 题（审核后最终版）
DRAFT_QUESTIONS_FILE = DATASET_DIR / "questions.draft.jsonl"  # LLM 自动生成待审核
RETRIEVAL_RESULTS_FILE = REPORTS_DIR / "retrieval_results.jsonl"  # 检索侧原始结果
GENERATION_RESULTS_FILE = REPORTS_DIR / "generation_results.jsonl"  # 生成侧原始结果
RAGAS_CACHE_DIR = REPORTS_DIR / "ragas_cache"  # RAGAS 评判 LLM 持久缓存

# ---------------------------------------------------------------------------
# Judge / 生成模型（云端，固定以保证可复现）
# ---------------------------------------------------------------------------
JUDGE_BASE_URL = CLOUD_BASE_URL
JUDGE_API_KEY = CLOUD_API_KEY
JUDGE_MODEL = CLOUD_MODEL  # 实测路由到 "DeepSeek V4 Flash Free"
JUDGE_TEMPERATURE = 0.0  # 评判必须确定性

# ---------------------------------------------------------------------------
# Embedding（与检索侧完全一致：本地 bge-large-en-v1.5 + "passage: " 前缀）
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = EMBEDDING_MODEL_NAME

# ---------------------------------------------------------------------------
# 检索模式与实验矩阵
# ---------------------------------------------------------------------------
# 模式定义：hybrid 模式下 alpha = BM25 权重（0=纯向量, 1=纯BM25）
RETRIEVAL_MODES = {
    "vector": {"hybrid": False, "alpha": None},
    "bm25": {"hybrid": True, "alpha": 1.0},
    "hybrid(0.25)": {"hybrid": True, "alpha": 0.25},
    "hybrid(0.5)": {"hybrid": True, "alpha": 0.5},
    "hybrid(0.75)": {"hybrid": True, "alpha": 0.75},
}

# 检索侧 top-k 集合（Recall@K / MRR 用）
RETRIEVAL_K_VALUES = [3, 5]

# 生成侧固定 top_k（控制成本：4 模式 × 50 题 ≈ 200 次生成）
GENERATION_TOP_K = 3
# 生成侧要评估的模式（可减少以控成本）
GENERATION_MODES = ["vector", "bm25", "hybrid(0.5)"]

# 每个模式单次检索返回的最大候选（供 Recall@K 计算，须 ≥ max(K)）
# 与主 config 的 RRF_CANDIDATE_POOL 保持一致，保证评估与线上检索公平
CANDIDATE_POOL = RRF_CANDIDATE_POOL

# ---------------------------------------------------------------------------
# 生成 prompt 模板（阶段 5 优化入口：改这里重跑即可）
# ---------------------------------------------------------------------------
GENERATION_SYSTEM_PROMPT = (
    "You are a research assistant for a paper on efficient LLM inference. "
    "Answer the user's question using ONLY the provided context. "
    "If the context does not contain the answer, say 'Insufficient context' and stop. "
    "Cite the source paper titles in brackets when used. Be concise."
)

# ---------------------------------------------------------------------------
# 难度分层（生成数据集用）
# ---------------------------------------------------------------------------
DIFFICULTY_TARGETS = {"easy": 15, "medium": 20, "hard": 15}
