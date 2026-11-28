"""TF-IDF baseline. Implemented as a reference for the vectorizer interface."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from ..schema import Passage


def vectorize(passages: list[Passage], cfg: dict) -> np.ndarray:
    vec = TfidfVectorizer(
        max_features=cfg.get("max_features", 20000),
        ngram_range=tuple(cfg.get("ngram_range", (1, 2))),
        stop_words="english",
        sublinear_tf=True,
    )
    return vec.fit_transform([p.text for p in passages]).toarray()
