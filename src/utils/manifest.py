"""The manifest system.

This is the single contract between `main.py` (which computes everything)
and `dashboard/` (which must never compute anything). Every artifact any
stage writes to disk is recorded here — path, format, shape, and which
stage produced it — plus per-stage status (running / complete / failed)
and timing. `main.py` finalizes all of this into
`results/<run_id>/metadata.json` at the end of the run.

Dashboard pages never open a cached file by guessing its path. They call
`ManifestReader.artifact(stage, name)` and get back a resolved, validated
path. This means renaming or moving where an artifact lives only requires
changing the `record(...)` call in the stage that writes it — no dashboard
page ever needs to change.
"""

from __future__ import annotations

import json
import platform
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class ArtifactRecord:
    stage: str
    name: str
    path: str
    format: str
    shape: list | None
    description: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "name": self.name,
            "path": self.path,
            "format": self.format,
            "shape": self.shape,
            "description": self.description,
            "created_at": self.created_at,
        }


@dataclass
class StageStatus:
    stage: str
    status: str = "pending"          # pending | running | complete | failed | skipped
    started_at: str | None = None
    completed_at: str | None = None
    elapsed_seconds: float | None = None
    error: str | None = None
    skip_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "status": self.status,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "elapsed_seconds": self.elapsed_seconds,
            "error": self.error,
            "skip_reason": self.skip_reason,
        }


class ManifestWriter:
    """Accumulates artifact + stage-status records during a pipeline run."""

    def __init__(self, run_id: str, run_dir: Path, config_snapshot: dict[str, Any]):
        self.run_id = run_id
        self.run_dir = run_dir
        self.config_snapshot = config_snapshot
        self.artifacts: list[ArtifactRecord] = []
        self.stages: dict[str, StageStatus] = {}
        self._stage_start_time: dict[str, float] = {}
        self.created_at = datetime.now(timezone.utc).isoformat()

    # -- stage lifecycle -----------------------------------------------------
    def start_stage(self, stage: str) -> None:
        import time
        self.stages[stage] = StageStatus(stage=stage, status="running", started_at=datetime.now(timezone.utc).isoformat())
        self._stage_start_time[stage] = time.perf_counter()

    def complete_stage(self, stage: str) -> None:
        import time
        st = self.stages.setdefault(stage, StageStatus(stage=stage))
        st.status = "complete"
        st.completed_at = datetime.now(timezone.utc).isoformat()
        st.elapsed_seconds = round(time.perf_counter() - self._stage_start_time.get(stage, time.perf_counter()), 3)

    def fail_stage(self, stage: str, error: str) -> None:
        import time
        st = self.stages.setdefault(stage, StageStatus(stage=stage))
        st.status = "failed"
        st.completed_at = datetime.now(timezone.utc).isoformat()
        st.elapsed_seconds = round(time.perf_counter() - self._stage_start_time.get(stage, time.perf_counter()), 3)
        st.error = error

    def skip_stage(self, stage: str, reason: str) -> None:
        self.stages[stage] = StageStatus(stage=stage, status="skipped", skip_reason=reason)

    # -- artifact recording ---------------------------------------------------
    def record(
        self,
        stage: str,
        name: str,
        path: str | Path,
        fmt: str,
        shape: list | tuple | None = None,
        description: str = "",
    ) -> None:
        """Record one artifact. `path` may be absolute or relative to CWD; stored relative to the run directory."""
        abs_path = Path(path).resolve()
        abs_run_dir = self.run_dir.resolve()
        try:
            rel_path = abs_path.relative_to(abs_run_dir)
        except ValueError:
            rel_path = abs_path  # lives outside the run dir — store the absolute path as-is
        self.artifacts.append(
            ArtifactRecord(
                stage=stage,
                name=name,
                path=str(rel_path),
                format=fmt,
                shape=list(shape) if shape is not None else None,
                description=description,
                created_at=datetime.now(timezone.utc).isoformat(),
            )
        )

    # -- intra-run lookups (used by later stages in the same `main.py` run) ---
    def find_artifact(self, stage: str, name: str) -> Path | None:
        """Resolve a previously-recorded artifact's absolute path within this run.

        Downstream stages call this instead of round-tripping through a
        finalized `metadata.json` (which doesn't exist yet mid-run) — the
        manifest object is passed directly from stage to stage by `main.py`.
        """
        for a in self.artifacts:
            if a.stage == stage and a.name == name:
                p = Path(a.path)
                return p if p.is_absolute() else (self.run_dir / p)
        return None

    # -- finalization ----------------------------------------------------------
    def finalize(self) -> dict[str, Any]:
        manifest = {
            "run_id": self.run_id,
            "created_at": self.created_at,
            "finalized_at": datetime.now(timezone.utc).isoformat(),
            "environment": {
                "python_version": sys.version.split()[0],
                "platform": platform.platform(),
            },
            "config_snapshot": self.config_snapshot,
            "stages": {name: st.to_dict() for name, st in self.stages.items()},
            "artifacts": [a.to_dict() for a in self.artifacts],
        }
        manifest_path = self.run_dir / "metadata.json"
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2, default=str)
        return manifest


class ManifestReader:
    """Read-only accessor used exclusively by the dashboard."""

    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        manifest_path = self.run_dir / "metadata.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"No metadata.json in {run_dir} — has the pipeline finished this run?")
        with open(manifest_path, "r", encoding="utf-8") as fh:
            self.manifest = json.load(fh)

    @property
    def run_id(self) -> str:
        return self.manifest["run_id"]

    def stage_status(self, stage: str) -> dict[str, Any] | None:
        return self.manifest["stages"].get(stage)

    def all_stage_statuses(self) -> dict[str, Any]:
        return self.manifest["stages"]

    def artifact(self, stage: str, name: str) -> Path | None:
        for a in self.manifest["artifacts"]:
            if a["stage"] == stage and a["name"] == name:
                p = Path(a["path"])
                return p if p.is_absolute() else (self.run_dir / p)
        return None

    def artifacts_for_stage(self, stage: str) -> list[dict[str, Any]]:
        return [a for a in self.manifest["artifacts"] if a["stage"] == stage]

    def config_snapshot(self) -> dict[str, Any]:
        return self.manifest.get("config_snapshot", {})


def list_runs(results_root: str | Path = "results") -> list[str]:
    root = Path(results_root)
    if not root.exists():
        return []
    runs = [p.name for p in root.iterdir() if p.is_dir() and (p / "metadata.json").exists()]
    return sorted(runs, reverse=True)


def latest_run(results_root: str | Path = "results") -> str | None:
    runs = list_runs(results_root)
    return runs[0] if runs else None
