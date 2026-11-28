"""LLM cluster labeling."""

from __future__ import annotations

import numpy as np

from .schema import Passage


def representative_passages(
    passages: list[Passage], X: np.ndarray, cluster_ids: np.ndarray, cluster_id: int, n: int
) -> list[Passage]:
    """TODO(owner): the n passages closest to the cluster centroid. Prefer spreading across
    documents (at most 2 per doc) so one novel doesn't define the label."""
    raise NotImplementedError


def label_cluster(reps: list[Passage], template: str) -> dict:
    """TODO(owner): llm.cached_call(template, task="cluster_label", passages=<numbered list>),
    parse JSON -> {"label", "description", "coherence", "outliers"}."""
    raise NotImplementedError
