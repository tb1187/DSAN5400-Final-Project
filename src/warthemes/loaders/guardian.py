"""Loader for The Guardian Open Platform API (1999-present, full text).

Notes:
- Needs GUARDIAN_API_KEY in .env (free developer key, non-commercial use).
- Request body text with show-fields=bodyText. rights = api_terms.

TODO(owner): implement download() and load().
"""

from __future__ import annotations

from typing import Iterator

from ..schema import Document
from .base import Loader, clean_text, count_words


class GuardianLoader(Loader):
    source = "guardian"

    def download(self) -> None:
        raise NotImplementedError

    def load(self) -> Iterator[Document]:
        raise NotImplementedError
