"""
Config — single source of truth for paths, model, and thresholds.

All modules import from here so that environment, directories, and
limits stay consistent across the entire harness.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=True)

# -- Workspace --
WORKDIR = Path.cwd()

# -- Model --
CLOUD_BASE_URL = os.getenv("CLOUD_BASE_URL", "https://api.deepseek.com/beta")
CLOUD_API_KEY = os.getenv("CLOUD_API_KEY", "")
CLOUD_MODEL = os.getenv("CLOUD_MODEL", "deepseek-chat")

MODEL = os.getenv("MODEL", CLOUD_MODEL)
PRIMARY_MODEL = MODEL
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL_ID")

# -- Local model for routing / simple tasks --
LOCAL_BASE_URL = os.getenv("LOCAL_BASE_URL")
LOCAL_MODEL = os.getenv("LOCAL_MODEL")
LOCAL_API_KEY = os.getenv("LOCAL_API_KEY")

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

# -- KG retrieval safety limits (防止上下文爆炸) --
KG_MAX_HOPS = 2  # 图谱检索最大跳数
KG_MAX_NODES = 20  # 子图返回最大节点数
KG_MAX_CHUNKS = 5  # RetrieveChunks 最大返回 Chunk 数

# -- Error recovery --
DEFAULT_MAX_TOKENS = 8000
ESCALATED_MAX_TOKENS = 16000
MAX_RETRIES = 3
MAX_CONSECUTIVE_529 = 2
MAX_RECOVERY_RETRIES = 2
BASE_DELAY_MS = 500
