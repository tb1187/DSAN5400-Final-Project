"""Claude and the baseline scored against the group's majority-vote labels (gold.csv).

    python scripts/04_model_scores.py

Claude's labels come from data/llm_labels/dev_v1; the baseline's are out-of-fold
predictions (grouped cross-validation, the same as scripts/train_baseline.py), so no
passage is scored by a model that was trained on it. Writes results/figures/model_scores.{png,csv}.
95% CIs resample whole speeches.
"""

import logging

import pandas as pd

from warthemes import DATA_DIR, LABELS_DIR, PASSAGES_PATH, RESULTS_DIR
from warthemes.classify import (
    DEFAULTS,
    TARGETS,
    cross_val_predict_grouped,
    training_labels,
)
from warthemes.io import passages_df
from warthemes.log import setup_logging
from warthemes.model_scores import plot_scores, score_table

logger = logging.getLogger("04_model_scores")

OUT = RESULTS_DIR / "figures"


def main() -> None:
    """Score Claude and the TF-IDF baseline against gold.csv; write the chart and table."""
    setup_logging()
    passages = passages_df(PASSAGES_PATH)
    gold = pd.read_csv(LABELS_DIR / "gold.csv", dtype=str, keep_default_na=False)[["passage_id", *TARGETS]]
    gold = gold.merge(passages[["passage_id", "doc_id"]], on="passage_id", validate="one_to_one")

    claude = pd.read_csv(DATA_DIR / "llm_labels" / "dev_v1" / "labels.csv", dtype=str, keep_default_na=False)
    sheets = [p for p in sorted(LABELS_DIR.glob("annotator_*.xlsx")) if p.stem.count("_") == 1]
    train = training_labels(sheets, LABELS_DIR / "gold.csv", passages)
    baseline = train[["passage_id"]].copy()
    for t in TARGETS:
        baseline[t] = cross_val_predict_grouped(train, t, DEFAULTS)

    table = score_table(gold, {"Claude": claude, "Baseline (TF-IDF + LR)": baseline})
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "model_scores.csv", index=False)
    plot_scores(
        table,
        OUT / "model_scores.png",
        "Classifier scores",
        f"Against the group's majority-vote labels ({len(gold)} passages) · lines: 95% CI",
    )
    logger.info(
        "\n%s",
        table.pivot_table(index=["target", "source"], columns="metric", values="value", sort=False).round(3),
    )
    logger.info(f"wrote {OUT / 'model_scores.png'}")


if __name__ == "__main__":
    main()
