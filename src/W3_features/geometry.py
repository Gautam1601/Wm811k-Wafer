"""Shared geometry primitives used by several feature modules.

Kept separate rather than duplicated in every `W3_features/*.py` module —
every feature family needs the wafer footprint (valid die area) and its
center/radius, and computing them inconsistently between modules would
make features subtly incomparable across the feature matrix.
"""

from __future__ import annotations

import numpy as np


def footprint_mask(wafer_map: np.ndarray, outside_value: int = 0) -> np.ndarray:
    return wafer_map != outside_value


def defect_mask(wafer_map: np.ndarray, defect_value: int = 2) -> np.ndarray:
    return wafer_map == defect_value


def center_and_radius(wafer_map: np.ndarray, outside_value: int = 0) -> tuple[float, float, float]:
    """Return (center_y, center_x, equivalent_radius) of the wafer footprint."""
    fp = footprint_mask(wafer_map, outside_value)
    ys, xs = np.nonzero(fp)
    if len(xs) == 0:
        h, w = wafer_map.shape
        return h / 2.0, w / 2.0, max(h, w) / 2.0
    center_y, center_x = float(ys.mean()), float(xs.mean())
    radius = float(np.sqrt(fp.sum() / np.pi))
    return center_y, center_x, radius


def radial_distance_grid(shape: tuple[int, int], center_y: float, center_x: float) -> np.ndarray:
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return np.sqrt((yy - center_y) ** 2 + (xx - center_x) ** 2)
