"""Spatial region density features.

Splits the wafer into a 5x5 grid and keeps the 13 regions that lie within
the circular wafer footprint (4 corner cells fall entirely outside a
circular wafer and are dropped) — the region layout used throughout the
WM811K feature-engineering literature. Each region's feature is the
percentage of its pixels that are defective, so the resulting 13-vector
is a coarse spatial fingerprint of *where* on the wafer defects
concentrate (center-heavy, edge-heavy, one quadrant, etc.) independent of
the wafer's absolute size.
"""

from __future__ import annotations

import numpy as np


def region_density_features(wafer_map: np.ndarray, defect_value: int = 2) -> np.ndarray:
    rows, cols = wafer_map.shape
    ind1 = np.arange(0, rows, max(1, rows // 5))
    ind2 = np.arange(0, cols, max(1, cols // 5))
    # guard against small canvases producing fewer than 5 boundary indices
    while len(ind1) < 5:
        ind1 = np.append(ind1, rows)
    while len(ind2) < 5:
        ind2 = np.append(ind2, cols)

    def density(region: np.ndarray) -> float:
        if region.size == 0:
            return 0.0
        return 100.0 * float(np.sum(region == defect_value)) / float(region.size)

    regions = [
        wafer_map[ind1[0]:ind1[1], :],
        wafer_map[:, ind2[4]:],
        wafer_map[ind1[4]:, :],
        wafer_map[:, ind2[0]:ind2[1]],
        wafer_map[ind1[1]:ind1[2], ind2[1]:ind2[2]],
        wafer_map[ind1[1]:ind1[2], ind2[2]:ind2[3]],
        wafer_map[ind1[1]:ind1[2], ind2[3]:ind2[4]],
        wafer_map[ind1[2]:ind1[3], ind2[1]:ind2[2]],
        wafer_map[ind1[2]:ind1[3], ind2[2]:ind2[3]],
        wafer_map[ind1[2]:ind1[3], ind2[3]:ind2[4]],
        wafer_map[ind1[3]:ind1[4], ind2[1]:ind2[2]],
        wafer_map[ind1[3]:ind1[4], ind2[2]:ind2[3]],
        wafer_map[ind1[3]:ind1[4], ind2[3]:ind2[4]],
    ]
    return np.array([density(r) for r in regions], dtype=np.float64)


FEATURE_NAMES = [f"spatial_region_{i + 1}_density" for i in range(13)]
