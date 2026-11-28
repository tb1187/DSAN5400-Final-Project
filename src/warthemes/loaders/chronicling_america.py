"""Loader for Library of Congress Chronicling America (historic newspapers, ~1770-1963).

Notes:
- Free API, no key required. Text is OCR and noisy: apply extra cleanup (hyphenated
  line breaks, stray characters) and consider dropping pages with low dictionary-word ratio.
- Articles are not separated on a page; you may need to cut a window around keyword hits.

TODO(owner): implement download() and load().
"""

from __future__ import annotations

from typing import Iterator

from ..schema import Document
from .base import Loader, clean_text, count_words


class ChroniclingAmericaLoader(Loader):
    source = "chronicling"

    def download(self) -> None:
        raise NotImplementedError

    def load(self) -> Iterator[Document]:
        raise NotImplementedError
