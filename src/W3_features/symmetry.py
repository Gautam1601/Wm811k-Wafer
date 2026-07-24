"""Symmetry features.

WM811K defect patterns have characteristic symmetry signatures: 'Donut'
and 'Edge-Ring' are close to fully rotationally symmetric, 'Center' is
symmetric under horizontal/vertical flip and 180-degree rotation, while
'Scratch' and 'Loc' are not symmetric under any of these. Each score is
the Intersection-over-Union between the defect mask and its transformed
copy — 1.0 means perfect symmetry under that transform, 0.0 means no
overlap at all.
"""

from __future__ import annotations

import numpy as np

FEATURE_NAMES = ["symmetry_horizontal", "symmetry_vertical", "symmetry_rotational_180"]


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0  # both empty -> trivially symmetric
    intersection = np.logical_and(a, b).sum()
    return float(intersection) / float(union)


def symmetry_features(wafer_map: np.ndarray, defect_value: int = 2) -> np.ndarray:
    dm = wafer_map == defect_value
    horizontal = _iou(dm, np.fliplr(dm))
    vertical = _iou(dm, np.flipud(dm))
    rotational = _iou(dm, np.rot90(dm, 2))
    return np.array([horizontal, vertical, rotational], dtype=np.float64)
