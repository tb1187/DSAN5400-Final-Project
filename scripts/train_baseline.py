"""Baseline stance and theme classifier: TF-IDF + logistic regression on the round-1 labels.

    python scripts/train_baseline.py              # cross-validated scores on dev
    python scripts/train_baseline.py --predict    # also label every passage in the corpus

Writes results/runs/baseline_<timestamp>/:
  metrics.json          scores per target, overall and on the 60 gold passages, with 95% CIs
  oof_predictions.csv   each labeled passage's out-of-fold prediction (for error analysis)
  predictions.csv       (--predict) a label for all passages, from a model fit on all labels

The scores here are dev cross-validation. The number we report comes later, from the
round-2 test labels.
"""

import argparse
import json
import logging
from datetime import datetime

import pandas as pd

from warthemes import LABELS_DIR, PASSAGES_PATH, RESULTS_DIR
from warthemes.classify import (
    DEFAULTS,
    TARGETS,
    bootstrap_ci,
    cross_val_predict_grouped,
    make_model,
    score,
    top_features,
    training_labels,
)
from warthemes.io import passages_df
from warthemes.log import setup_logging

logger = logging.getLogger("train_baseline")


def fmt(m: dict) -> str:
    """Format accuracy and macro-F1, with the majority-class reference, as one line."""
    return (
        f"acc {m['accuracy']:.3f}  macro-F1 {m['macro_f1']:.3f}   "
        f"(always '{m['majority_class']}': acc {m['majority_accuracy']:.3f}, "
        f"macro-F1 {m['majority_macro_f1']:.3f})"
    )


def main() -> None:
    """Cross-validate the baseline on the dev labels and write metrics; with --predict, label all passages."""
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predict", action="store_true", help="fit on all labels and label every passage")
    ap.add_argument("--C", type=float, default=DEFAULTS["C"])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    cfg = {**DEFAULTS, "C": args.C}

    sheets = [p for p in sorted(LABELS_DIR.glob("annotator_*.xlsx")) if p.stem.count("_") == 1]
    passages = passages_df(PASSAGES_PATH)
    df = training_labels(sheets, LABELS_DIR / "gold.csv", passages)
    logger.info(
        f"{len(df)} labeled passages from {df.doc_id.nunique()} speeches "
        f"({(df.label_source == 'gold').sum()} gold, {(df.label_source != 'gold').sum()} single-annotator)"
    )

    run = RESULTS_DIR / "runs" / f"baseline_{datetime.now():%Y%m%d-%H%M%S}"
    run.mkdir(parents=True)
    metrics = {
        "model": "tfidf+logreg",
        "config": {**cfg, "ngram_range": list(cfg["ngram_range"])},
        "n_train": len(df),
        "cv": "StratifiedGroupKFold by doc_id",
    }
    oof = df[["passage_id", "doc_id", "conflict", "label_source", *TARGETS]].copy()
    gold = (df.label_source == "gold").to_numpy()

    for target in TARGETS:
        pred = cross_val_predict_grouped(df, target, cfg, seed=args.seed)
        oof[f"pred_{target}"] = pred
        allm = score(df[target], pred)
        allm["ci95"] = {
            m: bootstrap_ci(df[target], pred, df.doc_id, m, seed=args.seed) for m in ("accuracy", "macro_f1")
        }
        goldm = score(df[target][gold], pred[gold])
        model = make_model(cfg, args.seed).fit(df["text"], df[target])
        metrics[target] = {"all_labeled": allm, "gold_only": goldm, "top_features": top_features(model)}

        lo, hi = allm["ci95"]["macro_f1"]
        logger.info(f"{target.upper()}  (dev, grouped 5-fold CV)")
        logger.info(f"all {allm['n']:>3}: {fmt(allm)}   macro-F1 95% CI [{lo:.2f}, {hi:.2f}]")
        logger.info(f"gold {goldm['n']:>2}: {fmt(goldm)}")
        logger.info("per class (P / R / F1, support):")
        for lab, c in allm["per_class"].items():
            logger.info(
                f"{lab:<22} {c['precision']:.2f} / {c['recall']:.2f} / {c['f1']:.2f}   {c['support']}"
            )
        cm = pd.DataFrame(allm["confusion"], index=allm["labels"], columns=allm["labels"])
        logger.info(
            "confusion (rows = true, cols = predicted):\n    %s", cm.to_string().replace("\n", "\n    ")
        )

    (run / "metrics.json").write_text(json.dumps(metrics, indent=2))
    oof.to_csv(run / "oof_predictions.csv", index=False)

    if args.predict:
        out = passages[["passage_id", "doc_id", "conflict", "year", "split"]].copy()
        for target in TARGETS:
            model = make_model(cfg, args.seed).fit(df["text"], df[target])
            out[target] = model.predict(passages["text"])
        out.to_csv(run / "predictions.csv", index=False)
        logger.info(f"labeled all {len(out)} passages")
    logger.info(f"wrote {run}")


if __name__ == "__main__":
    main()
