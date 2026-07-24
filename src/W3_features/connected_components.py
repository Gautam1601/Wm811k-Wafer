"""Connected-component statistics of the defect mask.

Distinguishes single-blob patterns (Center, Loc: one component) from
fragmented/distributed patterns (Random: many small components; Edge-Ring:
one large but topologically ring-shaped component) via component count and
size-distribution statistics, independent of the shape descriptors in
`shape_descriptors.py` which only look at the single largest component.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

FEATURE_NAMES = [
    "cc_count", "cc_mean_size", "cc_std_size", "cc_max_size_ratio",
    "cc_size_gini", "cc_largest_component_fraction",
]


def connected_component_features(wafer_map: np.ndarray, defect_value: int = 2) -> np.ndarray:
    mask = wafer_map == defect_value
    total_defect_pixels = int(mask.sum())
    if total_defect_pixels == 0:
        return np.zeros(len(FEATURE_NAMES), dtype=np.float64)

    labeled, n_components = ndi.label(mask, structure=np.ones((3, 3)))
    sizes = ndi.sum(mask, labeled, index=np.arange(1, n_components + 1))
    sizes = np.asarray(sizes, dtype=np.float64)

    mean_size = float(sizes.mean())
    std_size = float(sizes.std())
    max_size = float(sizes.max())
    largest_fraction = max_size / total_defect_pixels

    # Gini coefficient of component sizes: 0 = all components equal size, ->1 = one dominant component
    sorted_sizes = np.sort(sizes)
    n = len(sorted_sizes)
    cum = np.cumsum(sorted_sizes)
    gini = (n + 1 - 2 * np.sum(cum) / cum[-1]) / n if n > 0 and cum[-1] > 0 else 0.0

    return np.array([
        float(n_components), mean_size, std_size, max_size / total_defect_pixels,
        gini, largest_fraction,
    ], dtype=np.float64)
