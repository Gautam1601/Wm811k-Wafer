"""Radial (annular ring) density profile.

Complements the 5x5 grid in `spatial_density.py` with a rotation-invariant
view: divide the wafer footprint into `n_rings` concentric annuli by
distance from center and report defect density per annulus. This is what
separates 'Center' (dense innermost ring, empty outer rings) from
'Edge-Ring' (empty inner rings, dense outermost ring) independent of any
angular orientation — a 5x5 grid alone can't distinguish "ring" patterns
from "random but centrally biased" patterns as cleanly.
"""

from __future__ import annotations

import numpy as np

from .geometry import center_and_radius, defect_mask, footprint_mask, radial_distance_grid


def radial_profile_features(wafer_map: np.ndarray, n_rings: int = 8,
                             outside_value: int = 0, defect_value: int = 2) -> np.ndarray:
    cy, cx, radius = center_and_radius(wafer_map, outside_value)
    dist = radial_distance_grid(wafer_map.shape, cy, cx)
    fp = footprint_mask(wafer_map, outside_value)
    dm = defect_mask(wafer_map, defect_value)

    bin_edges = np.linspace(0, radius + 1e-6, n_rings + 1)
    densities = np.zeros(n_rings, dtype=np.float64)
    for i in range(n_rings):
        ring = fp & (dist >= bin_edges[i]) & (dist < bin_edges[i + 1])
        ring_pixels = int(ring.sum())
        densities[i] = 100.0 * float((ring & dm).sum()) / ring_pixels if ring_pixels > 0 else 0.0
    return densities


def radial_profile_feature_names(n_rings: int = 8) -> list[str]:
    return [f"radial_ring_{i + 1}_density" for i in range(n_rings)]
