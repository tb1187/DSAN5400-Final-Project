"""Report pairwise Cohen's kappa for stance and theme in the annotation sheets.

python scripts/check_agreement.py
"""

import logging
from pathlib import Path

import pandas as pd

from warthemes.evaluate import inter_annotator_kappa
from warthemes.io import read_label_table
from warthemes.log import setup_logging

logger = logging.getLogger("check_agreement")


def main() -> None:
    """Log Cohen's kappa for stance and theme for each pair of annotators."""
    setup_logging()
    labels_dir = Path(__file__).resolve().parents[1] / "data" / "labels"
    sheets = sorted(labels_dir.glob("annotator_*.xlsx"))
    if not sheets:
        raise SystemExit(f"No annotator spreadsheets found in {labels_dir}")

    columns = ["passage_id", "annotator", "stance", "theme"]
    labels = pd.concat([read_label_table(path)[columns] for path in sheets], ignore_index=True).replace(
        "", pd.NA
    )

    for column in ("stance", "theme"):
        logger.info(column.capitalize())
        scores = inter_annotator_kappa(labels, column=column)
        if scores.empty:
            logger.info("No annotator pairs share at least two labeled passages.")
        else:
            logger.info("\n%s", scores.to_string(index=False, float_format=lambda value: f"{value:.3f}"))


if __name__ == "__main__":
    main()
