"""Structured logging shared by every stage.

Rationale: `main.py` runs eight independent stages back-to-back. When a run
fails at 2am, the difference between "which stage failed and why" being
immediately obvious versus buried in interleaved print() output is the
difference between a five-minute fix and a lost afternoon. Every stage logs
through `get_stage_logger`, and both a human-readable console stream and a
per-run log file are always produced.
"""

from __future__ import annotations

import logging
import resource
import sys
import time
from pathlib import Path

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)-24s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_run_logging(run_dir: Path, run_id: str) -> Path:
    """Attach a file handler for this run to the root logger. Call once from main.py."""
    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / f"{run_id}.log"

    root = logging.getLogger()
    root.setLevel(logging.INFO)

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in root.handlers):
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        root.addHandler(console_handler)

    return log_path


def get_stage_logger(stage_name: str) -> logging.Logger:
    return logging.getLogger(stage_name)


def current_rss_mb() -> float:
    """Peak resident set size so far, in MB — logged at every stage boundary.

    Uses `resource.getrusage` (stdlib, no extra dependency). On Linux this is
    KB; on macOS it's bytes — normalize to MB either way so it's readable
    in the log regardless of platform.
    """
    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return max_rss / (1024 * 1024) if sys.platform == "darwin" else max_rss / 1024


class StageTimer:
    """Context manager that logs stage entry/exit and elapsed wall-clock time."""

    def __init__(self, logger: logging.Logger, stage_name: str):
        self.logger = logger
        self.stage_name = stage_name
        self._start = 0.0

    def __enter__(self) -> "StageTimer":
        self._start = time.perf_counter()
        self.logger.info("=== START %s ===", self.stage_name)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        elapsed = time.perf_counter() - self._start
        if exc_type is None:
            self.logger.info("=== DONE %s (%.2fs) ===", self.stage_name, elapsed)
        else:
            self.logger.error("=== FAILED %s (%.2fs): %s ===", self.stage_name, elapsed, exc_val)
        return False  # never suppress exceptions
