"""Inter-annotator agreement."""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import cohen_kappa_score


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
                rows.append(
                    {
                        "a": a,
                        "b": b,
                        "n": len(both),
                        "disagreements": int(both[a].ne(both[b]).sum()),
                        "kappa": cohen_kappa_score(both[a], both[b]),
                    }
                )
    return pd.DataFrame(rows)
