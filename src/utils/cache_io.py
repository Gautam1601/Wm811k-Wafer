"""Uniform artifact I/O.

Every stage writes through these functions rather than calling
`pd.to_parquet` / `np.save` / `joblib.dump` directly. This keeps file
formats consistent across the codebase and gives the dashboard's
`data_loader.py` a single counterpart module to import (see the mirrored
`load_*` functions there).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


def save_parquet(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def load_parquet(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def save_npy(array: np.ndarray, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, array)
    return path if path.suffix == ".npy" else path.with_suffix(".npy")


def load_npy(path: str | Path) -> np.ndarray:
    return np.load(path, allow_pickle=False)


def load_npy_mmap(path: str | Path) -> np.ndarray:
    """Memory-mapped read — use for any array that might be large at real-dataset scale
    (canonical_maps, tensor_maps, embeddings). The OS pages in only what's actually sliced,
    instead of the whole array being resident in the Python process's RSS at once."""
    return np.load(path, mmap_mode="r")


def save_joblib(obj: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    return path


def load_joblib(path: str | Path) -> Any:
    return joblib.load(path)


def save_json(obj: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=str)
    return path


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def save_csv(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path
