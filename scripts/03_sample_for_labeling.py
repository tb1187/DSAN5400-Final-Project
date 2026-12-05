"""Create labeling templates in data/labels/.

Every annotator gets a shared OVERLAP set (for inter-annotator agreement) plus their own
share of the remaining passages. Sampling is stratified by conflict x genre so thin cells
are still represented. Defaults to speeches (the primary corpus) from the dev split, and
to war-related passages only (>= 2 war terms; see warthemes/filters.py). A small random
sample of REJECTED passages goes to the overlap set's annotators as a recall check, so you
can report how many war-relevant passages the filter misses.

Sheets have no speaker/year/party columns, to limit bias from knowing who spoke or how the
war turned out. Note the passage_id still contains the doc_id; annotators should label from
the text column and not look it up.

    python scripts/03_sample_for_labeling.py --annotators tb am ch --overlap 50 --per-annotator 80
    python scripts/03_sample_for_labeling.py --annotators tb am ch --genres song poem --suffix secondary
"""

import argparse
import logging

import pandas as pd

from warthemes import LABELS_DIR, PASSAGES_PATH
from warthemes.codebook import example_passage_ids
from warthemes.filters import war_related
from warthemes.io import passages_df
from warthemes.labelsheet import write_label_sheet
from warthemes.log import setup_logging

logger = logging.getLogger("03_sample_for_labeling")


def stratified(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Sample about `n` rows spread evenly across conflict x genre groups."""
    if n >= len(df):
        return df.sample(frac=1, random_state=seed)
    groups = df.groupby(["conflict", "genre"], group_keys=False)
    per = max(1, n // groups.ngroups)
    picked = groups.apply(lambda g: g.sample(min(len(g), per), random_state=seed))
    rest = df.drop(picked.index)
    if len(picked) < n:
        picked = pd.concat([picked, rest.sample(n - len(picked), random_state=seed)])
    return picked.sample(frac=1, random_state=seed).head(n)


def main() -> None:
    """Filter and sample passages, then write one labeling sheet per annotator."""
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotators", nargs="+", required=True)
    ap.add_argument("--overlap", type=int, default=50)
    ap.add_argument("--per-annotator", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--genres", nargs="+", default=["speech"])
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--suffix", default="", help="e.g. 'secondary' -> annotator_tb_secondary.xlsx")
    ap.add_argument(
        "--war-related-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="only sample passages passing filters.war_related (default: on)",
    )
    ap.add_argument(
        "--recall-check",
        type=int,
        default=10,
        help="filter-rejected passages added to the shared overlap set (0 to disable)",
    )
    args = ap.parse_args()

    df = passages_df(PASSAGES_PATH)
    df = df[df["genre"].isin(args.genres)]
    if args.split != "all":
        df = df[df["split"] == args.split]
    if df.empty:
        raise SystemExit("no passages match --genres/--split")

    # codebook examples are shown to annotators, so labeling them would inflate agreement
    examples = example_passage_ids()
    n_before = len(df)
    df = df[~df["passage_id"].isin(examples)]
    logger.info(f"[codebook] excluded {n_before - len(df)} passages used as codebook examples")

    recall = df.iloc[0:0]
    if args.war_related_only:
        keep = df["text"].apply(war_related)
        rejected = df[~keep]
        df = df[keep]
        logger.info(f"[filter] {int(keep.sum())} war-related passages kept, {len(rejected)} rejected")
        if args.recall_check and len(rejected):
            recall = rejected.sample(min(args.recall_check, len(rejected)), random_state=args.seed)
            logger.info(
                f"[filter] {len(recall)} rejected passages added to the overlap set as a recall check "
                "(their passage_ids are listed in data/labels/recall_check_ids.txt)"
            )

    overlap = pd.concat([stratified(df, args.overlap, args.seed), recall])
    remaining = df.drop(overlap.index, errors="ignore")
    if len(recall):
        LABELS_DIR.mkdir(parents=True, exist_ok=True)
        (LABELS_DIR / "recall_check_ids.txt").write_text("\n".join(recall["passage_id"]) + "\n")
    LABELS_DIR.mkdir(parents=True, exist_ok=True)

    for i, name in enumerate(args.annotators):
        suffix = f"_{args.suffix}" if args.suffix else ""
        path = LABELS_DIR / f"annotator_{name}{suffix}.xlsx"
        if path.exists():
            logger.warning(f"{path} already exists; not overwriting someone's labels")
            continue
        own = stratified(remaining, args.per_annotator, args.seed + i + 1)
        remaining = remaining.drop(own.index)
        rows = pd.concat([overlap, own]).sample(frac=1, random_state=args.seed + i)
        write_label_sheet(rows, path, annotator=name)
        logger.info(f"{path}: {len(rows)} passages ({len(overlap)} shared)")


if __name__ == "__main__":
    main()
