"""Evaluation metrics. The headline result: clusters should track THEME, not GENRE."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_rand_score,
    cohen_kappa_score,
    normalized_mutual_info_score,
)


def agreement(cluster_ids: np.ndarray, labels: np.ndarray, *, drop_noise: bool = True) -> dict:
    """ARI and NMI between cluster assignments and a label column (theme OR genre).

    HDBSCAN noise (-1) is dropped by default; the noise fraction is reported so a method
    can't look good just by discarding hard passages.
    """
    cluster_ids, labels = np.asarray(cluster_ids), np.asarray(labels)
    keep = cluster_ids != -1 if drop_noise else np.ones(len(cluster_ids), bool)
    return {
        "ari": float(adjusted_rand_score(labels[keep], cluster_ids[keep])),
        "nmi": float(normalized_mutual_info_score(labels[keep], cluster_ids[keep])),
        "noise_frac": float(1 - keep.mean()),
    }


def theme_vs_genre(cluster_ids, themes, genres) -> dict:
    """The headline comparison. Good: high theme agreement, low genre agreement."""
    t, g = agreement(cluster_ids, themes), agreement(cluster_ids, genres)
    return {"theme": t, "genre": g, "theme_minus_genre_nmi": t["nmi"] - g["nmi"]}


def precision_at_k(X: np.ndarray, labels: np.ndarray, k: int = 5, exclude_same_doc=None) -> float:
    """Mean fraction of each passage's k nearest neighbors (cosine) sharing its label.

    Pass doc_ids as exclude_same_doc so neighbors from the same document don't count;
    otherwise adjacent chunks of one novel inflate the score.
    """
    labels = np.asarray(labels)
    Xn = X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)
    sims = Xn @ Xn.T
    np.fill_diagonal(sims, -np.inf)
    if exclude_same_doc is not None:
        d = np.asarray(exclude_same_doc)
        sims[d[:, None] == d[None, :]] = -np.inf
    scores = []
    for i in range(len(X)):
        valid = np.isfinite(sims[i])
        if valid.sum() == 0:
            continue
        kk = min(k, int(valid.sum()))
        nn = np.argsort(-sims[i])[:kk]
        scores.append(float((labels[nn] == labels[i]).mean()))
    return float(np.mean(scores)) if scores else float("nan")


def cluster_composition(cluster_ids, column) -> pd.DataFrame:
    """Per-cluster counts by a column (genre, conflict, theme) plus normalized entropy.
    Entropy near 0 = cluster drawn from one category (likely a genre/topic cluster)."""
    df = pd.crosstab(pd.Series(cluster_ids, name="cluster"), pd.Series(column, name="value"))
    p = df.div(df.sum(axis=1), axis=0)
    ent = -(p * np.log(p.where(p > 0, 1))).sum(axis=1)
    max_ent = np.log(df.shape[1]) if df.shape[1] > 1 else 1.0
    df["entropy_norm"] = ent / max_ent
    return df


def inter_annotator_kappa(labels: pd.DataFrame, column: str = "stance") -> pd.DataFrame:
    """Pairwise Cohen's kappa and disagreement counts on passages labeled by both annotators, for one label column
    ("stance" or "theme"; report both). `labels` is the concatenation of annotator CSVs."""
    wide = labels.pivot_table(index="passage_id", columns="annotator", values=column, aggfunc="first")
    names = list(wide.columns)
    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            both = wide[[a, b]].dropna()
            if len(both) >= 2:
                rows.append({
                    "a": a,
                    "b": b,
                    "n": len(both),
                    "disagreements": int(both[a].ne(both[b]).sum()),
                    "kappa": cohen_kappa_score(both[a], both[b]),
                })
    return pd.DataFrame(rows)


def majority_baseline(labels) -> float:
    """Accuracy of always predicting the most common label; context for the other numbers."""
    c = Counter(labels)
    return max(c.values()) / sum(c.values())
