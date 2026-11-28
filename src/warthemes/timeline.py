"""Stance and theme prevalence over time: the project's main finding.

Primary analysis: speeches only (the one genre covering every conflict). Other genres are a
secondary comparison, plotted separately per genre, never pooled with speeches, so a change
in genre mix can't masquerade as a change over time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import CONFLICT_ORDER


def share_by_conflict(df: pd.DataFrame, col: str = "stance") -> pd.DataFrame:
    """Share of passages in each category of `col` per conflict (rows sum to 1),
    rows in chronological order. `col` can be gold labels or classifier predictions."""
    share = pd.crosstab(df["conflict"], df[col], normalize="index")
    return share.reindex([c for c in CONFLICT_ORDER if c in share.index])


def bootstrap_share_ci(
    df: pd.DataFrame, col: str, value: str, n_boot: int = 2000, seed: int = 42
) -> pd.DataFrame:
    """Share of `col == value` per conflict with 95% CIs.

    Resamples DOCUMENTS (not passages) within each conflict, since passages from one speech
    aren't independent. Returns columns: conflict, share, lo, hi, n_docs, n_passages.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for conflict in [c for c in CONFLICT_ORDER if c in set(df["conflict"])]:
        sub = df[df["conflict"] == conflict]
        per_doc = sub.groupby("doc_id")[col].agg(lambda s: ((s == value).sum(), len(s)))
        hits = np.array([h for h, _ in per_doc])
        totals = np.array([n for _, n in per_doc])
        idx = rng.integers(0, len(per_doc), size=(n_boot, len(per_doc)))
        boots = hits[idx].sum(axis=1) / totals[idx].sum(axis=1)
        rows.append({
            "conflict": conflict,
            "share": hits.sum() / totals.sum(),
            "lo": float(np.percentile(boots, 2.5)),
            "hi": float(np.percentile(boots, 97.5)),
            "n_docs": len(per_doc),
            "n_passages": int(totals.sum()),
        })
    return pd.DataFrame(rows)


def plot_share(share: pd.DataFrame, path) -> None:
    """TODO(owner): stacked bar chart of share_by_conflict output, conflicts on the x-axis in
    the given (chronological) order; annotate n_docs per bar so thin conflicts are visible."""
    raise NotImplementedError
