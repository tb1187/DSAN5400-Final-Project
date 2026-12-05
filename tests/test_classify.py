import numpy as np
import pandas as pd
import pytest

from warthemes.classify import (
    bootstrap_ci,
    cross_val_predict_grouped,
    make_model,
    score,
    top_features,
    training_labels,
)
from warthemes.labelsheet import COLUMNS


def _sheet(path, annotator, rows):
    """Write a minimal annotator sheet with the given (passage_id, stance, theme) rows."""
    df = pd.DataFrame(
        [
            {
                **dict.fromkeys(COLUMNS, ""),
                "passage_id": p,
                "text": "t",
                "stance": s,
                "theme": t,
                "confidence": "2",
                "annotator": annotator,
            }
            for p, s, t in rows
        ]
    )
    with pd.ExcelWriter(path) as w:
        df.to_excel(w, sheet_name="labels", index=False)
    return path


def _passages(ids):
    """Make a passages DataFrame for the given passage ids."""
    return pd.DataFrame(
        {
            "passage_id": ids,
            "doc_id": [i.split("::")[0] for i in ids],
            "conflict": "wwi",
            "split": "dev",
            "text": [f"text {i}" for i in ids],
        }
    )


def test_training_labels_prefers_gold(tmp_path):
    """Training labels use gold.csv for shared passages and the annotator's label elsewhere."""
    a = _sheet(
        tmp_path / "annotator_a.xlsx",
        "a",
        [("presidency_1::000", "pro", "justification"), ("presidency_1::001", "neutral", "other")],
    )
    b = _sheet(
        tmp_path / "annotator_b.xlsx",
        "b",
        [("presidency_1::000", "neutral", "other"), ("presidency_2::000", "pro", "unity_resolve")],
    )
    gold = tmp_path / "gold.csv"
    pd.DataFrame([{"passage_id": "presidency_1::000", "stance": "pro", "theme": "justification"}]).to_csv(
        gold, index=False
    )
    df = training_labels(
        [a, b], gold, _passages(["presidency_1::000", "presidency_1::001", "presidency_2::000"])
    )
    assert len(df) == 3
    row = df.set_index("passage_id").loc["presidency_1::000"]
    assert (row.stance, row.label_source) == ("pro", "gold")
    assert df.set_index("passage_id").at["presidency_2::000", "label_source"] == "single:b"


def test_training_labels_rejects_unadjudicated_overlap(tmp_path):
    """Training labels rejects unadjudicated overlap."""
    a = _sheet(tmp_path / "annotator_a.xlsx", "a", [("presidency_1::000", "pro", "justification")])
    b = _sheet(tmp_path / "annotator_b.xlsx", "b", [("presidency_1::000", "neutral", "other")])
    gold = tmp_path / "gold.csv"
    pd.DataFrame(columns=["passage_id", "stance", "theme"]).to_csv(gold, index=False)
    with pytest.raises(ValueError, match="not in gold"):
        training_labels([a, b], gold, _passages(["presidency_1::000"]))


def _toy(n_docs=20, per_doc=5):
    """Make a toy labeled set whose words predict stance and theme, `per_doc` passages per document."""
    rows = []
    for d in range(n_docs):
        stance = "pro" if d % 2 else "neutral"
        word = "fight victory" if stance == "pro" else "budget tariff"
        rows += [
            {
                "passage_id": f"presidency_{d}::{i:03d}",
                "doc_id": f"presidency_{d}",
                "stance": stance,
                "text": f"{word} filler{d} words{i}",
            }
            for i in range(per_doc)
        ]
    return pd.DataFrame(rows)


def test_grouped_cv_learns_and_holds_out_whole_docs():
    """Grouped cv learns and holds out whole docs."""
    df = _toy()
    pred = cross_val_predict_grouped(df, "stance", {"min_df": 1})
    assert (pred == df["stance"]).mean() > 0.9
    m = score(df["stance"], pred)
    assert m["majority_accuracy"] == 0.5 and m["macro_f1"] > 0.9
    feats = top_features(make_model({"min_df": 1}).fit(df["text"], df["stance"]))
    assert set(feats) == {"neutral", "pro"} and feats["pro"][0] in {"fight", "victory", "fight victory"}


def test_score_and_bootstrap():
    """score() gives correct accuracy and recall; the bootstrap CI of a perfect score is [1, 1]."""
    y = np.array(["pro"] * 8 + ["anti"] * 2)
    m = score(y, np.array(["pro"] * 10))
    assert m["accuracy"] == 0.8 and m["per_class"]["anti"]["recall"] == 0.0
    lo, hi = bootstrap_ci(y, y, groups=np.arange(10), metric="accuracy")
    assert lo == hi == 1.0
