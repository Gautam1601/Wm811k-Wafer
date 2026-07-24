"""The dashboard's single I/O boundary.

Every page imports from here, never from `src.W*` and never calls
`pd.read_parquet` / `np.load` / `joblib.load` directly. This is what makes
"the dashboard never computes anything" enforceable by inspection: grep
for `import src.W` under `dashboard/` and it will not appear anywhere.

All loaders are wrapped in `st.cache_data` / `st.cache_resource` keyed on
file path — switching the run in the sidebar (which changes the resolved
paths) automatically invalidates the right cache entries without any
manual cache-clearing logic.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.utils.manifest import ManifestReader, latest_run, list_runs  # noqa: E402
from src.utils.ragged_array import RaggedArrayReader  # noqa: E402

RESULTS_ROOT = Path("results")


@st.cache_data(show_spinner=False)
def get_available_runs() -> list[str]:
    return list_runs(RESULTS_ROOT)


@st.cache_resource(show_spinner=False)
def get_manifest_reader(run_id: str) -> ManifestReader:
    return ManifestReader(RESULTS_ROOT / run_id)


@st.cache_data(show_spinner=False)
def load_parquet_cached(path: str) -> pd.DataFrame | None:
    if path is None or not Path(path).exists():
        return None
    return pd.read_parquet(path)


@st.cache_data(show_spinner=False)
def load_npy_cached(path: str) -> np.ndarray | None:
    if path is None or not Path(path).exists():
        return None
    return np.load(path, allow_pickle=False)


@st.cache_resource(show_spinner=False)
def load_npy_mmap_cached(path: str) -> np.ndarray | None:
    """Memory-mapped read for potentially large arrays (canonical_maps at real dataset
    scale) — pages in only the rows a page actually indexes, not the whole array."""
    if path is None or not Path(path).exists():
        return None
    return np.load(path, mmap_mode="r")


@st.cache_resource(show_spinner=False)
def get_ragged_reader(path: str) -> RaggedArrayReader | None:
    """Opens W1's raw `wafer_maps.bin` as a memmap for O(1)-memory single-wafer lookups."""
    if path is None or not Path(path).exists():
        return None
    return RaggedArrayReader(path)


def read_raw_wafer(reader: RaggedArrayReader, byte_offset: int, height: int, width: int) -> np.ndarray:
    """Fetch exactly one raw wafer map — never loads the other ~800K wafers in the file."""
    return reader.read(int(byte_offset), int(height), int(width))


@st.cache_data(show_spinner=False)
def load_json_cached(path: str) -> dict | None:
    if path is None or not Path(path).exists():
        return None
    import json
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_resource(show_spinner=False)
def load_joblib_cached(path: str):
    if path is None or not Path(path).exists():
        return None
    return joblib.load(path)


def artifact_path(reader: ManifestReader, stage: str, name: str) -> str | None:
    p = reader.artifact(stage, name)
    return str(p) if p is not None else None


def stage_complete(reader: ManifestReader, stage: str) -> bool:
    status = reader.stage_status(stage)
    return status is not None and status.get("status") == "complete"
