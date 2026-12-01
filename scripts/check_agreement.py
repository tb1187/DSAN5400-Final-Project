"""Report pairwise Cohen's kappa for stance and theme in the annotation sheets.

    python scripts/check_agreement.py
"""

from pathlib import Path

import pandas as pd

from warthemes.evaluate import inter_annotator_kappa
from warthemes.io import read_label_table


def main() -> None:
    labels_dir = Path(__file__).resolve().parents[1] / "data" / "labels"
    sheets = sorted(labels_dir.glob("annotator_*.xlsx"))
    if not sheets:
        raise SystemExit(f"No annotator spreadsheets found in {labels_dir}")

    columns = ["passage_id", "annotator", "stance", "theme"]
    labels = pd.concat(
        [read_label_table(path)[columns] for path in sheets], ignore_index=True
    ).replace("", pd.NA)

    for column in ("stance", "theme"):
        print(f"\n{column.capitalize()}")
        scores = inter_annotator_kappa(labels, column=column)
        if scores.empty:
            print("No annotator pairs share at least two labeled passages.")
        else:
            print(scores.to_string(index=False, float_format=lambda value: f"{value:.3f}"))


if __name__ == "__main__":
    main()
