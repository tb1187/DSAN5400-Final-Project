"""Settle labeling disagreements as a group, then write data/labels/gold.csv.

    python scripts/adjudicate.py make     # write data/labels/adjudication.xlsx for the meeting
    python scripts/adjudicate.py status   # how many disputes are decided so far
    python scripts/adjudicate.py apply    # build gold.csv once every dispute is decided

`make` lists only the shared passages where someone disagreed, with everyone's votes and
notes. In the meeting, fill in the yellow cells for each row: final_stance, final_theme,
confidence and a one-line rationale (plus codebook_change if the ruling should become a
rule). Green cells are fields everyone already agreed on; change them only on purpose.

`apply` refuses to write gold.csv until every row is decided. Unanimous passages go into
gold.csv as `consensus`; disputed ones as `majority` (followed a 2-1 vote on every disputed
field) or `group` (three-way split or majority overruled), with the rationale in `notes`.
"""

import argparse
import logging
import tempfile
from pathlib import Path

from warthemes import LABELS_DIR
from warthemes.adjudicate import (
    build_gold,
    disputes,
    load_annotations,
    read_decisions,
    shared_passages,
    sheet_has_decisions,
    write_adjudication_sheet,
)
from warthemes.log import setup_logging

logger = logging.getLogger("adjudicate")

SHEET_PATH = LABELS_DIR / "adjudication.xlsx"
GOLD_PATH = LABELS_DIR / "gold.csv"
RECALL_PATH = LABELS_DIR / "recall_check_ids.txt"


def main() -> None:
    """Run the make, status or apply command."""
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["make", "status", "apply"])
    ap.add_argument("--force", action="store_true", help="make: overwrite a sheet that has decisions in it")
    args = ap.parse_args()

    sheets = sorted(LABELS_DIR.glob("annotator_*.xlsx"))
    sheets = [p for p in sheets if p.stem.count("_") == 1]  # round 1 only, not annotator_tb_test.xlsx
    if not sheets:
        raise SystemExit(f"no annotator sheets in {LABELS_DIR}")
    try:
        shared = shared_passages(load_annotations(sheets))
    except ValueError as e:
        raise SystemExit(str(e))
    recall = set(RECALL_PATH.read_text().split()) if RECALL_PATH.exists() else set()
    table = disputes(shared)
    n_shared = shared["passage_id"].nunique()

    if args.command == "make":
        if sheet_has_decisions(SHEET_PATH) and not args.force:
            raise SystemExit(f"{SHEET_PATH} already has decisions in it; use --force to start over")
        write_adjudication_sheet(table, SHEET_PATH, recall)
        n_stance = table["disputed"].str.contains("stance").sum()
        n_theme = table["disputed"].str.contains("theme").sum()
        logger.info(
            f"{n_shared} shared passages: {n_shared - len(table)} unanimous, {len(table)} to discuss "
            f"({n_stance} stance, {n_theme} theme)"
        )
        logger.info(f"wrote {SHEET_PATH}")
        return

    if not SHEET_PATH.exists():
        raise SystemExit(f"{SHEET_PATH} not found; run `make` first")
    gold, problems = build_gold(shared, read_decisions(SHEET_PATH), recall)
    decided = gold["resolution"].isin(["majority_vote", "discussed"]).sum()
    logger.info(f"{decided} of {len(table)} disputes decided; {n_shared - len(table)} unanimous")
    if problems:
        logger.warning("Still to do:\n  %s", "\n  ".join(problems))
    if args.command == "status" or problems:
        if args.command == "apply":
            raise SystemExit("gold.csv not written")
        return

    with tempfile.NamedTemporaryFile("w", dir=LABELS_DIR, suffix=".csv", delete=False) as tmp:
        gold.to_csv(tmp.name, index=False)
    Path(tmp.name).replace(GOLD_PATH)
    overturned = (gold["went_with_majority"] == "no").sum()
    logger.info(f"wrote {GOLD_PATH}: {len(gold)} labels {gold['resolution'].value_counts().to_dict()}")
    logger.info(f"the group overruled a majority vote on {overturned}")
    logger.info(f"stance: {gold['stance'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
