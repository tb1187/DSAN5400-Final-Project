"""Loader for song lyrics from an existing dataset (e.g. a Kaggle lyrics dataset).

Notes:
- Do NOT scrape lyrics sites; use a downloaded dataset placed in data/raw/lyrics/.
- Select songs from a curated list (CSV: title, artist, conflict, year), e.g. built from
  Wikipedia's lists of anti-war and patriotic songs, then match titles in the dataset.
  Log unmatched titles.
- Modern songs: rights = copyrighted_excerpt. Older public-domain songs (Civil War, WWI)
  may need to be added by hand from public-domain sources.

TODO(owner): implement download() and load().
"""

from __future__ import annotations

from typing import Iterator

from ..schema import Document
from .base import Loader, clean_text, count_words


class LyricsLoader(Loader):
    source = "lyrics"

    def download(self) -> None:
        raise NotImplementedError

    def load(self) -> Iterator[Document]:
        raise NotImplementedError
