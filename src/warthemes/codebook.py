"""Load the stance/theme codebook (config/codebook.yaml) and its examples."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import yaml

from . import CONFIG_DIR

CODEBOOK_PATH = CONFIG_DIR / "codebook.yaml"
ELLIPSIS = "[...]"


def load_codebook(path: Path = CODEBOOK_PATH) -> dict:
    """Read the codebook YAML file into a dict."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def iter_examples(codebook: dict) -> Iterator[dict]:
    """Every labeled example in the codebook: stance examples, theme examples, hard cases."""
    for section in ("stances", "themes"):
        for entry in codebook.get(section, {}).values():
            yield from entry.get("examples") or []
    yield from codebook.get("hard_cases") or []


def example_passage_ids(codebook: dict | None = None) -> set[str]:
    """Passage ids used as codebook examples; excluded from labeling sheets."""
    return {ex["passage_id"] for ex in iter_examples(codebook or load_codebook())}


def _norm(text: str) -> str:
    """Collapse all whitespace to single spaces, for text comparison."""
    return re.sub(r"\s+", " ", text).strip()


def excerpt_matches(excerpt: str, passage_text: str) -> bool:
    """True if every part of `excerpt` (split on "[...]") appears verbatim, in order,
    in the passage (whitespace-insensitive)."""
    text, pos = _norm(passage_text), 0
    for part in (_norm(p) for p in excerpt.split(ELLIPSIS)):
        if not part:
            continue
        i = text.find(part, pos)
        if i < 0:
            return False
        pos = i + len(part)
    return True
