"""Schema resolution for the WM811K / LSWMD dataset.

WM811K distributions in the wild are not schema-stable: column names vary
in capitalization between mirrors, and `failureType` / `trianTestLabel`
are stored as `numpy.ndarray` objects wrapping a single string
(`array([['Center']], dtype='<U8')`) for labeled rows and an *empty* array
for unlabeled rows — a side effect of how the original MATLAB export was
converted to a pickled DataFrame. Any ingestion layer that assumes
`df['failureType'] == 'Center'` will silently produce zero matches on the
real file. This module is the one place that quirk is handled.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class SchemaError(RuntimeError):
    """Raised when required columns cannot be resolved from the raw dataframe."""


def resolve_columns(df: pd.DataFrame, column_aliases: dict[str, list[str]]) -> pd.DataFrame:
    """Rename whatever columns are present to the canonical WM811K names.

    Matching is case-insensitive and whitespace-tolerant so that mirrors
    using `wafer_map` or `WaferMap` resolve the same as the canonical
    `waferMap`, without the caller needing to know which variant they have.
    """
    normalized_lookup = {c.strip().lower(): c for c in df.columns}
    rename_map: dict[str, str] = {}
    missing: list[str] = []

    for canonical, aliases in column_aliases.items():
        found = None
        for alias in aliases:
            key = alias.strip().lower()
            if key in normalized_lookup:
                found = normalized_lookup[key]
                break
        if found is None:
            missing.append(canonical)
        elif found != canonical:
            rename_map[found] = canonical

    if missing:
        raise SchemaError(
            f"Could not resolve required column(s) {missing} from available "
            f"columns {list(df.columns)}. Add the real column name as an "
            f"alias in config/config.yaml → dataset.column_aliases."
        )

    return df.rename(columns=rename_map)


def decode_nested_label(cell) -> str | None:
    """Decode WM811K's `array([['Center']], dtype='<U8')` label encoding.

    Returns the plain string label, or None if the wafer is unlabeled
    (empty array — WM811K's convention for "no failureType/split known").
    Also tolerates plain strings and None, so ingestion works unchanged
    against dataset mirrors that have already been flattened.
    """
    if cell is None:
        return None
    if isinstance(cell, str):
        stripped = cell.strip()
        return stripped if stripped else None
    if isinstance(cell, np.ndarray):
        flat = cell.flatten()
        if flat.size == 0:
            return None
        value = flat[0]
        if isinstance(value, np.ndarray):
            return decode_nested_label(value)
        text = str(value).strip()
        return text if text else None
    if isinstance(cell, (list, tuple)):
        return decode_nested_label(np.array(cell, dtype=object)) if cell else None
    # fall back to string coercion for any other scalar-like type
    text = str(cell).strip()
    return text if text else None


def wafer_map_dims(wafer_map: np.ndarray) -> tuple[int, int]:
    arr = np.asarray(wafer_map)
    if arr.ndim != 2:
        raise SchemaError(f"waferMap must be 2D, got shape {arr.shape}")
    return int(arr.shape[0]), int(arr.shape[1])
