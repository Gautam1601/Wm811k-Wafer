"""Canonicalization: variable-dimension wafer maps -> fixed-size canvas.

WM811K lots were fabricated on different wafer/die geometries, so raw
`waferMap` arrays range from roughly 6x21 up to 300x202 in the real
dataset. Every downstream stage (feature extraction on a fixed spatial
grid, CNN training with batched tensors) needs a common canvas size. We
resize with **nearest-neighbor** interpolation only — the pixel values
{0, 1, 2} are categorical labels, not intensities, so any interpolation
that blends values (bilinear, bicubic) would invent nonexistent pixel
classes at every edge.
"""

from __future__ import annotations

import cv2
import numpy as np

_INTERP_MAP = {
    "nearest": cv2.INTER_NEAREST,
    "nearest_exact": cv2.INTER_NEAREST_EXACT,
}


def canonicalize_wafer_map(
    wafer_map: np.ndarray,
    canonical_size: tuple[int, int],
    interpolation: str = "nearest",
) -> np.ndarray:
    """Resize a single wafer map to `canonical_size` = (H, W), preserving categorical values."""
    interp = _INTERP_MAP.get(interpolation, cv2.INTER_NEAREST)
    h, w = canonical_size
    # cv2.resize takes (width, height)
    resized = cv2.resize(wafer_map.astype(np.uint8), (w, h), interpolation=interp)
    return resized


def canonicalize_batch(
    wafer_maps: list[np.ndarray],
    canonical_size: tuple[int, int],
    interpolation: str = "nearest",
) -> np.ndarray:
    """Resize a list of variable-size wafer maps into a single stacked (N, H, W) uint8 array."""
    out = np.empty((len(wafer_maps), canonical_size[0], canonical_size[1]), dtype=np.uint8)
    for i, wm in enumerate(wafer_maps):
        out[i] = canonicalize_wafer_map(wm, canonical_size, interpolation)
    return out
