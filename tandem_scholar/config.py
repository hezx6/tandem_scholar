"""
Config — single source of truth for paths, model, and thresholds.

All modules import from here so that environment, directories, and
limits stay consistent across the entire harness.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
import torch

# 项目根目录 = config.py 的上两级（tandem_scholar/config.py → 项目根）。
# 无论从哪个目录启动应用，都从这里加载 .env，避免依赖进程工作目录。
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=True)

# -- Workspace --
WORKDIR = Path.cwd()

# -- Model --
CLOUD_BASE_URL = os.getenv("CLOUD_BASE_URL")
CLOUD_API_KEY = os.getenv("CLOUD_API_KEY")
CLOUD_MODEL = os.getenv("CLOUD_MODEL")

PRIMARY_MODEL = CLOUD_MODEL
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL_ID")

# -- Local model for routing / simple tasks --
LOCAL_BASE_URL = os.getenv("LOCAL_BASE_URL")
LOCAL_MODEL = os.getenv("LOCAL_MODEL")
LOCAL_API_KEY = os.getenv("LOCAL_API_KEY")

# -- Local model sampling parameters --
LOCAL_TEMPERATURE = float(os.getenv("LOCAL_TEMPERATURE", "0.7"))
LOCAL_TOP_P = float(os.getenv("LOCAL_TOP_P", "0.9"))
LOCAL_TOP_K = int(os.getenv("LOCAL_TOP_K", "50"))

# -- Directories (dot-prefixed = internal state) --
SKILLS_DIR = WORKDIR / "skills"
TEAM_DIR = WORKDIR / ".team"
INBOX_DIR = TEAM_DIR / "inbox"
TASKS_DIR = WORKDIR / ".tasks"
TRANSCRIPT_DIR = WORKDIR / ".transcripts"
MEMORY_DIR = WORKDIR / ".memory"
MEMORY_INDEX = MEMORY_DIR / "MEMORY.md"
WORKTREES_DIR = WORKDIR / ".worktrees"
TOOL_RESULTS_DIR = WORKDIR / ".task_outputs" / "tool-results"
LOGS_DIR = WORKDIR / "logs"
DURABLE_CRON_PATH = WORKDIR / ".scheduled_tasks.json"

# -- Thresholds --
TOKEN_THRESHOLD = 100_000  # trigger auto-compact
POLL_INTERVAL = 5  # seconds between idle polls
IDLE_TIMEOUT = 60  # seconds before autonomous agent shuts down
MAX_TOOL_OUTPUT = 50_000  # characters
CONTEXT_LIMIT = 50_000  # bytes before auto-compact
PERSIST_THRESHOLD = 30_000  # bytes before persisting large output
KEEP_RECENT_TOOL_RESULTS = 3

# -- Knowledge Graph (Neo4j) --
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")

# -- Vector DB (ChromaDB) --
CHROMA_DB_DIR = WORKDIR / "paper_kg" / "chroma_db"
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    str(WORKDIR / "paper_kg" / "Models" / "BAAI" / "bge-large-en-v1.5"),
)
CHROMA_COLLECTION = "academic_papers"

# -- Device (auto-detect GPU/CPU) --
DEVICE = os.getenv("EMBEDDING_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")

# -- KG retrieval safety limits (防止上下文爆炸) --
KG_MAX_HOPS = 2  # 图谱检索最大跳数
KG_MAX_NODES = 20  # 子图返回最大节点数
KG_MAX_CHUNKS = 5  # RetrieveChunks 最大返回 Chunk 数

# -- BM25 Hybrid Search --
BM25_ENABLED = os.getenv("BM25_ENABLED", "true").lower() == "true"  # 是否启用 BM25
BM25_ALPHA = float(os.getenv("BM25_ALPHA", "0.5"))  # α: BM25权重 (1-α为向量权重), 0=纯向量, 1=纯BM25
BM25_K1 = float(os.getenv("BM25_K1", "1.5"))  # BM25 参数 k1 (词频饱和度)
BM25_B = float(os.getenv("BM25_B", "0.75"))  # BM25 参数 b (文档长度归一化)
RRF_CANDIDATE_POOL = 60  # RRF 融合候选池：向量/BM25 各取前 N 参与融合（越大越稳，召回更高）

# -- Error recovery --
DEFAULT_MAX_TOKENS = 8000
ESCALATED_MAX_TOKENS = 16000
MAX_RETRIES = 3
MAX_CONSECUTIVE_529 = 2
MAX_RECOVERY_RETRIES = 2
BASE_DELAY_MS = 500
