"""Gray-Level Co-occurrence Matrix (GLCM) texture features.

Computed directly on the 3-level categorical wafer map (0=outside,
1=normal, 2=defect) — texture here isn't about grayscale intensity but
about *spatial co-occurrence of die states*, which is exactly what
distinguishes a scattered 'Random' pattern (low correlation, high
contrast between neighboring pixels) from a spatially coherent 'Donut'
ring (high correlation, low contrast) at the pixel-adjacency level.
"""

from __future__ import annotations

import numpy as np
from skimage.feature import graycomatrix, graycoprops

_PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]


def glcm_feature_names(distances: list[int], angles_deg: list[int]) -> list[str]:
    names = []
    for prop in _PROPS:
        for d in distances:
            for a in angles_deg:
                names.append(f"glcm_{prop}_d{d}_a{a}")
    return names


def glcm_features(wafer_map: np.ndarray, distances: list[int], angles_deg: list[int], levels: int = 3) -> np.ndarray:
    angles_rad = [np.deg2rad(a) for a in angles_deg]
    img = wafer_map.astype(np.uint8)

    glcm = graycomatrix(
        img, distances=distances, angles=angles_rad,
        levels=levels, symmetric=True, normed=True,
    )

    feats = []
    for prop in _PROPS:
        values = graycoprops(glcm, prop)  # shape (n_distances, n_angles)
        feats.extend(values.flatten().tolist())
    return np.array(feats, dtype=np.float64)
