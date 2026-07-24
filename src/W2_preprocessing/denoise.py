"""Denoising: remove isolated single/double-pixel defect speckle.

AOI (automated optical inspection) sensors that produced the original
WM811K wafer maps occasionally flag a lone die as failed due to sensor
noise rather than a true process excursion. These isolated 1-2 pixel
"defects" have no spatial structure and, left in, inflate connected-
component counts and corrupt shape descriptors (Hu moments, GLCM) computed
downstream in W3. We remove only components at or below
`min_component_pixels` — never anything from the actual defect pattern.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def remove_speckle(wafer_map: np.ndarray, failed_value: int, min_component_pixels: int = 2) -> np.ndarray:
    """Return a copy of `wafer_map` with tiny isolated failed-die components downgraded to normal."""
    defect_mask = wafer_map == failed_value
    if not defect_mask.any():
        return wafer_map.copy()

    labeled, n_components = ndi.label(defect_mask, structure=np.ones((3, 3)))
    if n_components == 0:
        return wafer_map.copy()

    sizes = ndi.sum(defect_mask, labeled, index=np.arange(1, n_components + 1))
    tiny_labels = np.nonzero(sizes <= min_component_pixels)[0] + 1

    if tiny_labels.size == 0:
        return wafer_map.copy()

    tiny_mask = np.isin(labeled, tiny_labels)
    cleaned = wafer_map.copy()
    # Downgrade to "normal die" (1) rather than "outside" (0) — a denoised
    # defect pixel was still a real die position, just not a failed one.
    cleaned[tiny_mask] = 1
    return cleaned


def denoise_batch(wafer_maps: np.ndarray, failed_value: int, min_component_pixels: int = 2) -> np.ndarray:
    out = np.empty_like(wafer_maps)
    for i in range(wafer_maps.shape[0]):
        out[i] = remove_speckle(wafer_maps[i], failed_value, min_component_pixels)
    return out
