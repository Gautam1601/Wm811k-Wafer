"""Distance-transform features.

Two distinct distance fields, both informative for wafer defect patterns:

  1. Distance of each defect pixel from the wafer *center* — separates
     center-biased patterns from edge-biased ones (redundant with, but a
     continuous complement to, the discrete radial-ring histogram in
     `radial.py`).
  2. Distance of each defect pixel from the nearest *wafer boundary*
     (Euclidean distance transform of the footprint mask) — small values
     mean defects sit right at the physical wafer edge (Edge-Ring,
     Edge-Loc); large values mean defects are interior (Center, Loc).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .geometry import center_and_radius, footprint_mask, radial_distance_grid

FEATURE_NAMES = [
    "dist_center_mean", "dist_center_std", "dist_center_max_ratio",
    "dist_edge_mean", "dist_edge_std", "dist_edge_min",
]


def distance_transform_features(wafer_map: np.ndarray, defect_value: int = 2, outside_value: int = 0) -> np.ndarray:
    dm = wafer_map == defect_value
    if dm.sum() == 0:
        return np.zeros(len(FEATURE_NAMES), dtype=np.float64)

    cy, cx, radius = center_and_radius(wafer_map, outside_value)
    dist_from_center = radial_distance_grid(wafer_map.shape, cy, cx)
    center_dists = dist_from_center[dm]

    fp = footprint_mask(wafer_map, outside_value)
    # distance of every in-footprint pixel from the nearest *background* (outside-wafer) pixel
    edt = ndi.distance_transform_edt(fp)
    edge_dists = edt[dm]

    return np.array([
        float(center_dists.mean()) / (radius + 1e-6),
        float(center_dists.std()) / (radius + 1e-6),
        float(center_dists.max()) / (radius + 1e-6),
        float(edge_dists.mean()),
        float(edge_dists.std()),
        float(edge_dists.min()),
    ], dtype=np.float64)
