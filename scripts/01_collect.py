"""Run loaders and write data/documents.jsonl.

    python scripts/01_collect.py                       # all loaders
    python scripts/01_collect.py presidency gutenberg  # just some
    python scripts/01_collect.py --no-download         # parse existing raw files only
    python scripts/01_collect.py presidency --force    # allow a source's document count to shrink

Safeguard: if a loader returns fewer documents than the corpus already has for that
source (typically because the raw files aren't downloaded on this machine), the existing
documents are kept and a warning is printed. Use --force when shrinking is intended.
"""

import argparse
import logging
import sys

from warthemes import DOCUMENTS_PATH
from warthemes.collect import merge_source
from warthemes.io import read_documents, write_jsonl
from warthemes.loaders import ALL_LOADERS
from warthemes.log import setup_logging

logger = logging.getLogger("01_collect")


def main() -> None:
    """Run the selected loaders and write data/documents.jsonl."""
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="*", default=list(ALL_LOADERS))
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument(
        "--force", action="store_true", help="replace a source's documents even if the loader returned fewer"
    )
    args = ap.parse_args()

    docs = read_documents(DOCUMENTS_PATH) if DOCUMENTS_PATH.exists() else []

    for name in args.sources:
        if name not in ALL_LOADERS:
            sys.exit(f"unknown source {name!r}; choose from {sorted(ALL_LOADERS)}")
        loader = ALL_LOADERS[name]()
        try:
            if not args.no_download:
                loader.download()
            new = list(loader.load())
        except NotImplementedError:
            logger.warning(f"{name}: loader not implemented yet")
            continue
        docs, warning = merge_source(docs, name, new, force=args.force)
        if warning:
            logger.warning(warning)
        else:
            logger.info(f"{name}: {len(new)} documents")

    n = write_jsonl(sorted(docs, key=lambda d: d.doc_id), DOCUMENTS_PATH, unique_key="doc_id")
    logger.info(f"wrote {n} documents -> {DOCUMENTS_PATH}")


if __name__ == "__main__":
    main()
