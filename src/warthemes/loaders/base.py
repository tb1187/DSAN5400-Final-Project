"""Loader interface. Each source gets one subclass that yields Document records."""

from __future__ import annotations

import re
import unicodedata
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path

from .. import DATA_DIR
from ..schema import Document


class Loader(ABC):
    #: short lowercase source name, used as the doc_id prefix and the raw-data folder name
    """Base class for a data source: download raw files, then yield Document records."""

    source: str

    def __init__(self, raw_dir: Path | None = None):
        """Set the raw-data folder (default data/raw/<source>/) and create it."""
        self.raw_dir = Path(raw_dir) if raw_dir else DATA_DIR / "raw" / self.source
        self.raw_dir.mkdir(parents=True, exist_ok=True)

    def download(self) -> None:
        """Fetch raw files into self.raw_dir. Should skip files that already exist,
        so reruns don't re-hit the source. Override if the source needs downloading."""

    @abstractmethod
    def load(self) -> Iterator[Document]:
        """Parse files in self.raw_dir and yield validated Documents."""

    # helpers for subclasses -------------------------------------------------

    def make_doc_id(self, *parts: object) -> str:
        """Make a doc_id of the form '<source>_<slug of parts>'."""
        return f"{self.source}_{slugify('-'.join(str(p) for p in parts))}"


def slugify(text: str, max_len: int = 80) -> str:
    """Make a lowercase ASCII slug of `text` with hyphens, at most `max_len` characters."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    return text[:max_len].rstrip("-")


def count_words(text: str) -> int:
    """Count the whitespace-separated words in `text`."""
    return len(text.split())


def clean_text(text: str) -> str:
    """Basic normalization shared by all loaders: unify quotes/whitespace, keep line breaks
    (they matter for poems and songs)."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
