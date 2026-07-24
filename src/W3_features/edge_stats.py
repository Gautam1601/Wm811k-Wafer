"""Edge-band statistics.

Defines an outer ring ("edge band") of the wafer footprint as the region
within `band_frac` of the wafer radius from the physical boundary
(computed via binary erosion, following standard practice for isolating
edge-exclusion zones in wafer inspection). Reports what fraction of total
defects fall in that band versus the interior — the single most direct
signal separating 'Edge-Ring' / 'Edge-Loc' from every interior-biased
pattern.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .geometry import center_and_radius, footprint_mask

FEATURE_NAMES = ["edge_band_defect_density", "edge_band_defect_fraction", "interior_defect_density"]


def edge_band_mask(wafer_map: np.ndarray, band_frac: float = 0.12, outside_value: int = 0) -> np.ndarray:
    fp = footprint_mask(wafer_map, outside_value)
    _, _, radius = center_and_radius(wafer_map, outside_value)
    k = max(1, int(round(band_frac * radius)))
    eroded = ndi.binary_erosion(fp, iterations=k)
    return fp & ~eroded


def edge_statistics_features(wafer_map: np.ndarray, band_frac: float = 0.12,
                              defect_value: int = 2, outside_value: int = 0) -> np.ndarray:
    fp = footprint_mask(wafer_map, outside_value)
    dm = wafer_map == defect_value
    band = edge_band_mask(wafer_map, band_frac, outside_value)
    interior = fp & ~band

    total_defects = int(dm.sum())
    band_defects = int((dm & band).sum())
    interior_defects = int((dm & interior).sum())

    band_pixels = int(band.sum())
    interior_pixels = int(interior.sum())

    edge_density = 100.0 * band_defects / band_pixels if band_pixels > 0 else 0.0
    interior_density = 100.0 * interior_defects / interior_pixels if interior_pixels > 0 else 0.0
    edge_fraction = float(band_defects) / total_defects if total_defects > 0 else 0.0

    return np.array([edge_density, edge_fraction, interior_density], dtype=np.float64)
