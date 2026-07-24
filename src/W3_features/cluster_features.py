"""Cluster analysis of defect pixel coordinates.

Runs DBSCAN directly on (row, col) coordinates of defective die positions.
Unlike `connected_components.py` (strict 8-connectivity, i.e. pixels must
physically touch), DBSCAN with `eps` > 1 groups defects that are *close*
but not touching — the more forgiving notion of "cluster" that matches how
a process engineer would visually group a loosely scattered defect region.
Comparing DBSCAN cluster count against connected-component count is itself
informative: a wide gap indicates many small physically-separate specks
that are nonetheless spatially concentrated.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import DBSCAN

FEATURE_NAMES = [
    "cluster_count", "cluster_noise_fraction", "cluster_largest_fraction",
    "cluster_mean_size", "cluster_size_std",
]


def cluster_features(wafer_map: np.ndarray, defect_value: int = 2, eps: float = 3.0, min_samples: int = 3) -> np.ndarray:
    ys, xs = np.nonzero(wafer_map == defect_value)
    if len(xs) < min_samples:
        return np.zeros(len(FEATURE_NAMES), dtype=np.float64)

    coords = np.column_stack([ys, xs]).astype(np.float64)
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(coords)

    unique_labels = [l for l in np.unique(labels) if l != -1]
    n_clusters = len(unique_labels)
    noise_fraction = float(np.sum(labels == -1)) / len(labels)

    if n_clusters == 0:
        return np.array([0.0, noise_fraction, 0.0, 0.0, 0.0], dtype=np.float64)

    sizes = np.array([np.sum(labels == l) for l in unique_labels], dtype=np.float64)
    return np.array([
        float(n_clusters), noise_fraction, float(sizes.max()) / len(labels),
        float(sizes.mean()), float(sizes.std()),
    ], dtype=np.float64)
