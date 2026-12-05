"""Segment data/documents.jsonl into data/passages.jsonl and print a coverage table."""

import logging

import pandas as pd
import yaml

from warthemes import CONFIG_DIR, DOCUMENTS_PATH, PASSAGES_PATH
from warthemes.io import read_documents, write_jsonl
from warthemes.log import setup_logging
from warthemes.segment import SegmentConfig, segment_all

logger = logging.getLogger("02_segment")


def main() -> None:
    """Segment all documents into passages and write data/passages.jsonl."""
    setup_logging()
    exp = yaml.safe_load((CONFIG_DIR / "experiment.yaml").read_text())
    seg = exp["segmentation"]
    cfg = SegmentConfig(
        min_words=seg["min_words"],
        target_words=seg["target_words"],
        max_words=seg["max_words"],
        whole_text_genres=tuple(seg["whole_text_genres"]),
        max_passages_per_doc=seg["max_passages_per_doc"],
        seed=exp["seed"],
    )
    passages = list(segment_all(read_documents(DOCUMENTS_PATH), cfg))
    n = write_jsonl(passages, PASSAGES_PATH, unique_key="passage_id")
    logger.info(f"wrote {n} passages -> {PASSAGES_PATH}")

    # the conflict x genre grid: shows which cells are thin before you start labeling
    df = pd.DataFrame([p.model_dump() for p in passages])
    logger.info("\n%s", pd.crosstab(df["conflict"], df["genre"], margins=True))


if __name__ == "__main__":
    main()
