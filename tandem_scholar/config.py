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
ANTHROPIC_BASE_URL = os.getenv("ANTHROPIC_BASE_URL")
if ANTHROPIC_BASE_URL:
    os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)

MODEL = os.getenv("MODEL", "deepseek-v4-flash")
PRIMARY_MODEL = MODEL
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL_ID")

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

# -- Error recovery --
DEFAULT_MAX_TOKENS = 8000
ESCALATED_MAX_TOKENS = 16000
MAX_RETRIES = 3
MAX_CONSECUTIVE_529 = 2
MAX_RECOVERY_RETRIES = 2
BASE_DELAY_MS = 500
