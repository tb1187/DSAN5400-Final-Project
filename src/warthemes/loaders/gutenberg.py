"""Loader for Project Gutenberg poems and novels.

Notes:
- Keep a manifest (CSV: gutenberg_id, title, author, genre, conflict, year) in
  data/raw/gutenberg/ listing exactly which works are included.
- Strip the Gutenberg license header/footer (*** START OF ... *** / *** END OF ... ***).
- For poetry collections, yield ONE Document per poem, not per book.
- Use the year of first publication, not the Gutenberg release year.

TODO(owner): implement download() and load().
"""

from __future__ import annotations

from typing import Iterator

from ..schema import Document
from .base import Loader, clean_text, count_words


class GutenbergLoader(Loader):
    source = "gutenberg"

    def download(self) -> None:
        raise NotImplementedError

    def load(self) -> Iterator[Document]:
        raise NotImplementedError
