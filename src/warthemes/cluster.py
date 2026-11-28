"""Dimensionality reduction + clustering. Same settings for every vectorizer."""

from __future__ import annotations

import numpy as np


def reduce(X: np.ndarray, cfg: dict, seed: int) -> np.ndarray:
    """TODO(owner): UMAP with cfg params (n_components, n_neighbors, min_dist, metric),
    random_state=seed. For TF-IDF, consider TruncatedSVD to ~100 dims first."""
    raise NotImplementedError


def cluster(X: np.ndarray, cfg: dict, seed: int, n_themes: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (cluster_ids, probabilities).

    - kmeans: k = n_themes when cfg["k"] == "from_codebook"; probability = 1.0
    - hdbscan: noise points get cluster_id -1; probability from hdbscan's probabilities_
    TODO(owner)
    """
    raise NotImplementedError
