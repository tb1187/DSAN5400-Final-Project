"""Run loaders and write data/documents.jsonl.

    python scripts/01_collect.py                       # all loaders
    python scripts/01_collect.py presidency gutenberg  # just some
    python scripts/01_collect.py --no-download         # parse existing raw files only
"""

import argparse
import sys

from warthemes import DOCUMENTS_PATH
from warthemes.io import read_documents, write_jsonl
from warthemes.loaders import ALL_LOADERS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="*", default=list(ALL_LOADERS))
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args()

    # keep documents from sources we're not re-running
    existing = read_documents(DOCUMENTS_PATH) if DOCUMENTS_PATH.exists() else []
    docs = [d for d in existing if d.source not in args.sources]

    for name in args.sources:
        if name not in ALL_LOADERS:
            sys.exit(f"unknown source {name!r}; choose from {sorted(ALL_LOADERS)}")
        loader = ALL_LOADERS[name]()
        try:
            if not args.no_download:
                loader.download()
            new = list(loader.load())
        except NotImplementedError:
            print(f"[skip] {name}: loader not implemented yet")
            docs += [d for d in existing if d.source == name]
            continue
        print(f"[ok]   {name}: {len(new)} documents")
        docs += new

    n = write_jsonl(sorted(docs, key=lambda d: d.doc_id), DOCUMENTS_PATH, unique_key="doc_id")
    print(f"wrote {n} documents -> {DOCUMENTS_PATH}")


if __name__ == "__main__":
    main()
