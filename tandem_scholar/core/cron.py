"""
Cron Scheduler — time-based task injection into the agent loop.

Supports standard 5-field cron expressions (minute hour dom month dow)
with step values (*/5), lists (1,3,5), and ranges (1-5).  Jobs can be
recurring or one-shot, durable (persisted to disk) or session-only.

Derived from: s20_comprehensive/code.py (learn-claude-code)
"""

from __future__ import annotations

import json
import random
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from tandem_scholar.config import DURABLE_CRON_PATH


@dataclass
class CronJob:
    id: str
    cron: str
    prompt: str
    recurring: bool = True
    durable: bool = True


# ---------------------------------------------------------------------------
# Cron expression parsing
# ---------------------------------------------------------------------------
def _cron_field_matches(field: str, value: int) -> bool:
    if field == "*":
        return True
    if field.startswith("*/"):
        step = int(field[2:])
        return step > 0 and value % step == 0
    if "," in field:
        return any(_cron_field_matches(part.strip(), value) for part in field.split(","))
    if "-" in field:
        lo, hi = field.split("-", 1)
        return int(lo) <= value <= int(hi)
    return value == int(field)


def cron_matches(cron_expr: str, dt: datetime) -> bool:
    fields = cron_expr.strip().split()
    if len(fields) != 5:
        return False
    minute, hour, dom, month, dow = fields
    dow_val = (dt.weekday() + 1) % 7
    m = _cron_field_matches(minute, dt.minute)
    h = _cron_field_matches(hour, dt.hour)
    dom_ok = _cron_field_matches(dom, dt.day)
    month_ok = _cron_field_matches(month, dt.month)
    dow_ok = _cron_field_matches(dow, dow_val)
    if not (m and h and month_ok):
        return False
    if dom == "*" and dow == "*":
        return True
    if dom == "*":
        return dow_ok
    if dow == "*":
        return dom_ok
    return dom_ok or dow_ok


def _validate_cron_field(field: str, lo: int, hi: int) -> str | None:
    if field == "*":
        return None
    if field.startswith("*/"):
        step = field[2:]
        if not step.isdigit() or int(step) <= 0:
            return f"Invalid step: {field}"
        return None
    if "," in field:
        for part in field.split(","):
            err = _validate_cron_field(part.strip(), lo, hi)
            if err:
                return err
        return None
    if "-" in field:
        left, right = field.split("-", 1)
        if not left.isdigit() or not right.isdigit():
            return f"Invalid range: {field}"
        a, b = int(left), int(right)
        if a < lo or a > hi or b < lo or b > hi:
            return f"Range {field} out of bounds [{lo}-{hi}]"
        if a > b:
            return f"Range start > end: {field}"
        return None
    if not field.isdigit():
        return f"Invalid field: {field}"
    value = int(field)
    if value < lo or value > hi:
        return f"Value {value} out of bounds [{lo}-{hi}]"
    return None


def validate_cron(cron_expr: str) -> str | None:
    fields = cron_expr.strip().split()
    if len(fields) != 5:
        return f"Expected 5 fields, got {len(fields)}"
    bounds = [(0, 59), (0, 23), (1, 31), (1, 12), (0, 6)]
    names = ["minute", "hour", "day-of-month", "month", "day-of-week"]
    for field, (lo, hi), name in zip(fields, bounds, names):
        err = _validate_cron_field(field, lo, hi)
        if err:
            return f"{name}: {err}"
    return None


# ---------------------------------------------------------------------------
# CronScheduler
# ---------------------------------------------------------------------------
class CronScheduler:
    """
    Schedule and fire cron jobs on a background thread.

    Usage::

        sched = CronScheduler()
        sched.schedule("0 9 * * 1", "Check weekly literature", recurring=True)
        sched.start()   # background thread

        # In agent loop:
        for job in sched.consume():
            messages.append({"role": "user", "content": f"[Scheduled] {job.prompt}"})
    """

    def __init__(self, durable_path: Path | None = None) -> None:
        self.durable_path = durable_path or DURABLE_CRON_PATH
        self._jobs: dict[str, CronJob] = {}
        self._queue: list[CronJob] = []
        self._lock = threading.Lock()
        self._last_fired: dict[str, str] = {}
        self._load_durable()

    # -- persistence --------------------------------------------------------
    def _save_durable(self) -> None:
        durable = [asdict(j) for j in self._jobs.values() if j.durable]
        self.durable_path.write_text(json.dumps(durable, indent=2))

    def _load_durable(self) -> None:
        if not self.durable_path.exists():
            return
        try:
            for item in json.loads(self.durable_path.read_text()):
                job = CronJob(**item)
                if not validate_cron(job.cron):
                    self._jobs[job.id] = job
        except Exception:
            pass

    # -- schedule / cancel --------------------------------------------------
    def schedule(
        self,
        cron: str,
        prompt: str,
        recurring: bool = True,
        durable: bool = True,
    ) -> CronJob | str:
        err = validate_cron(cron)
        if err:
            return f"Error: {err}"

        job = CronJob(
            id=f"cron_{random.randint(0, 999_999):06d}",
            cron=cron,
            prompt=prompt,
            recurring=recurring,
            durable=durable,
        )
        with self._lock:
            self._jobs[job.id] = job
        if durable:
            self._save_durable()
        return job

    def cancel(self, job_id: str) -> str:
        with self._lock:
            job = self._jobs.pop(job_id, None)
        if not job:
            return f"Job {job_id} not found"
        if job.durable:
            self._save_durable()
        return f"Cancelled {job_id}"

    def list_all(self) -> list[CronJob]:
        with self._lock:
            return list(self._jobs.values())

    # -- execution loop (runs in background thread) -------------------------
    def _loop(self) -> None:
        while True:
            time.sleep(1)
            now = datetime.now()
            marker = now.strftime("%Y-%m-%d %H:%M")
            with self._lock:
                for job in list(self._jobs.values()):
                    try:
                        if cron_matches(job.cron, now) and self._last_fired.get(job.id) != marker:
                            self._queue.append(job)
                            self._last_fired[job.id] = marker
                            if not job.recurring:
                                self._jobs.pop(job.id, None)
                                if job.durable:
                                    self._save_durable()
                    except Exception as exc:
                        print(f"  \033[31m[cron error] {job.id}: {exc}\033[0m")

    def start(self) -> None:
        """Launch the background scheduler thread."""
        threading.Thread(target=self._loop, daemon=True).start()

    # -- consume (called from agent loop) -----------------------------------
    def consume(self) -> list[CronJob]:
        with self._lock:
            fired = list(self._queue)
            self._queue.clear()
        return fired
