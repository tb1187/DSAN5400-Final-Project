"""Raw sentence-transformer embeddings of passage text."""

from __future__ import annotations

import numpy as np

from ..schema import Passage


def vectorize(passages: list[Passage], cfg: dict) -> np.ndarray:
    """TODO(owner): encode [p.text for p in passages] with SentenceTransformer(cfg["model"]),
    normalize_embeddings=True. Consider caching embeddings to disk (they're slow on CPU)."""
    raise NotImplementedError
