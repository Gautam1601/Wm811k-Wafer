"""Hu moments: 7 translation/scale/rotation-invariant shape descriptors.

Computed on the binary defect mask directly (not just the largest
component) via `cv2.moments` + `cv2.HuMoments`, so scattered patterns like
'Random' — which don't have one dominant blob — still contribute a
meaningful, comparable descriptor. Log-transformed per convention (raw Hu
moments span many orders of magnitude, which would otherwise dominate any
distance-based downstream model).
"""

from __future__ import annotations

import cv2
import numpy as np

FEATURE_NAMES = [f"hu_moment_{i + 1}" for i in range(7)]


def hu_moment_features(wafer_map: np.ndarray, defect_value: int = 2) -> np.ndarray:
    mask = (wafer_map == defect_value).astype(np.uint8)
    if mask.sum() == 0:
        return np.zeros(7, dtype=np.float64)

    moments = cv2.moments(mask, binaryImage=True)
    hu = cv2.HuMoments(moments).flatten()

    # log-scale while preserving sign, guarding against log(0)
    signed_log_hu = np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    return signed_log_hu.astype(np.float64)
