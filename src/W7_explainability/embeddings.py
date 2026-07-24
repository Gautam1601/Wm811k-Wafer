"""Embedding projection for visualization.

Reduces a feature space (classical W4 features, or W6's learned CNN
embeddings when available) to 2D for the dashboard's embedding scatter
plot. PCA is deterministic and fast; t-SNE better separates non-linear
cluster structure at the cost of run-to-run stochasticity and speed —
both are supported, toggled via `explainability.embedding_projection.method`.
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler


def project_2d(X: np.ndarray, method: str = "pca", seed: int = 42) -> np.ndarray:
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    X_scaled = StandardScaler().fit_transform(X)

    if method == "tsne":
        n_samples = X_scaled.shape[0]
        perplexity = min(30, max(5, n_samples // 10))
        reducer = TSNE(n_components=2, random_state=seed, perplexity=perplexity, init="pca")
        return reducer.fit_transform(X_scaled)

    reducer = PCA(n_components=2, random_state=seed)
    return reducer.fit_transform(X_scaled)
