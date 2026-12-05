"""Lightweight baseline classifier for stance and theme: TF-IDF + logistic regression.

It is the comparison point for the LLM classifier: what simple word statistics can do with
our ~300 hand labels.

Training data (round 1, all dev split):
- the 60 shared passages use the adjudicated label from gold.csv,
- the other 240 use the one annotator who labeled them.

Evaluation is cross-validation grouped by speech (doc_id), so passages from one speech are
never on both sides of a fold. Neighboring passages share wording, so an ungrouped split
would make the baseline look better than it is.
"""

from __future__ import annotations

import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from .io import read_label_table
from .schema import Label

TARGETS = ("stance", "theme")
DEFAULTS = {"ngram_range": (1, 2), "min_df": 2, "C": 1.0, "n_splits": 5}


def training_labels(annotator_paths: list[Path], gold_path: Path, passages: pd.DataFrame) -> pd.DataFrame:
    """One row per labeled passage: passage_id, stance, theme, label_source, plus the
    passage's text, doc_id, conflict and split. Gold wins over individual labels."""
    gold = pd.read_csv(gold_path, dtype=str, keep_default_na=False)
    gold = gold.assign(label_source="gold")[["passage_id", *TARGETS, "label_source"]]

    single = []
    for path in annotator_paths:
        sheet = read_label_table(path)
        for row in sheet.to_dict("records"):
            if row["passage_id"] in set(gold["passage_id"]):
                continue
            # incomplete -> error; secondary_theme isn't used here, so a duplicate of theme is ignored
            Label.model_validate({**{k: row.get(k, "") for k in Label.model_fields}, "secondary_theme": ""})
            single.append(
                {
                    "passage_id": row["passage_id"],
                    "stance": row["stance"],
                    "theme": row["theme"],
                    "label_source": f"single:{row['annotator']}",
                }
            )
    single = pd.DataFrame(single, columns=gold.columns)
    dup = single["passage_id"].duplicated()
    if dup.any():
        raise ValueError(
            f"labeled by more than one annotator but not in gold.csv: {list(single[dup].passage_id)[:5]}"
        )

    labels = pd.concat([gold, single], ignore_index=True)
    meta = passages[["passage_id", "doc_id", "conflict", "split", "text"]]
    out = labels.merge(meta, on="passage_id", how="left", validate="one_to_one")
    if out["text"].isna().any():
        raise ValueError(f"labels for unknown passages: {list(out[out.text.isna()].passage_id)[:5]}")
    return out


def make_model(cfg: dict | None = None, seed: int = 42) -> Pipeline:
    """Make the TF-IDF + logistic regression pipeline, with `cfg` values over DEFAULTS."""
    cfg = {**DEFAULTS, **(cfg or {})}
    return Pipeline(
        [
            # no stop-word list: "not", "no", "never" carry stance
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=tuple(cfg["ngram_range"]),
                    min_df=cfg["min_df"],
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            # balanced weights so the model doesn't just predict "pro" everywhere
            (
                "clf",
                LogisticRegression(C=cfg["C"], class_weight="balanced", max_iter=5000, random_state=seed),
            ),
        ]
    )


def cross_val_predict_grouped(
    df: pd.DataFrame, target: str, cfg: dict | None = None, seed: int = 42
) -> np.ndarray:
    """Out-of-fold predictions; each speech's passages are held out together."""
    cfg = {**DEFAULTS, **(cfg or {})}
    y, groups = df[target].to_numpy(), df["doc_id"].to_numpy()
    folds = StratifiedGroupKFold(n_splits=cfg["n_splits"], shuffle=True, random_state=seed)
    pred = np.empty(len(df), dtype=object)
    with warnings.catch_warnings():
        # rare classes (e.g. 3 trauma_aftermath) can't appear in every fold; expected, not an error
        warnings.filterwarnings("ignore", message="The least populated class", category=UserWarning)
        splits = list(folds.split(df["text"], y, groups))
    for train, test in splits:
        model = make_model(cfg, seed).fit(df["text"].iloc[train], y[train])
        pred[test] = model.predict(df["text"].iloc[test])
    return pred


def score(y_true, y_pred, labels: list[str] | None = None) -> dict:
    """Accuracy, macro-F1, per-class P/R/F1 and confusion matrix, next to the scores of
    always predicting the most common class."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = labels or sorted(set(y_true) | set(y_pred))
    majority = Counter(y_true).most_common(1)[0][0]
    p, r, f, n = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {
        "n": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "majority_class": majority,
        "majority_accuracy": float(np.mean(y_true == majority)),
        "majority_macro_f1": float(
            f1_score(y_true, np.full(len(y_true), majority), labels=labels, average="macro", zero_division=0)
        ),
        "per_class": {
            lab: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(n[i])}
            for i, lab in enumerate(labels)
        },
        "labels": labels,
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def bootstrap_ci(
    y_true,
    y_pred,
    groups,
    metric: str = "macro_f1",
    n_boot: int = 1000,
    seed: int = 42,
    labels: list[str] | None = None,
) -> tuple[float, float]:
    """95% interval for a metric, resampling whole speeches (passages within a speech aren't
    independent)."""
    y_true, y_pred, groups = map(np.asarray, (y_true, y_pred, groups))
    labels = labels or sorted(set(y_true) | set(y_pred))
    docs = np.unique(groups)
    idx_by_doc = {d: np.flatnonzero(groups == d) for d in docs}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([idx_by_doc[d] for d in rng.choice(docs, len(docs), replace=True)])
        if metric == "accuracy":
            vals.append(accuracy_score(y_true[idx], y_pred[idx]))
        else:
            vals.append(f1_score(y_true[idx], y_pred[idx], labels=labels, average="macro", zero_division=0))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def top_features(model: Pipeline, k: int = 12) -> dict[str, list[str]]:
    """Highest-weighted n-grams per class, to see what the model keys on."""
    vocab = np.asarray(model.named_steps["tfidf"].get_feature_names_out())
    clf = model.named_steps["clf"]
    coef = clf.coef_
    if coef.shape[0] == 1:  # binary: one row, positive = classes_[1]
        coef = np.vstack([-coef[0], coef[0]])
    return {str(c): list(vocab[np.argsort(-coef[i])[:k]]) for i, c in enumerate(clf.classes_)}
