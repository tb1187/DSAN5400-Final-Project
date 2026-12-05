"""Single source of truth for record types and allowed values.

Every JSONL line is validated against these models on read and write (see io.py),
so a typo like conflict="WW1" fails immediately instead of creating a new category.
"""

from __future__ import annotations

import math
import re
from datetime import date as Date
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Genre(str, Enum):
    """Type of text."""

    speech = "speech"
    poem = "poem"
    song = "song"
    novel = "novel"
    news = "news"


class Conflict(str, Enum):
    """Declared in chronological order; CONFLICT_ORDER below relies on this."""

    civil_war = "civil_war"
    spanish_american = "spanish_american"
    wwi = "wwi"
    wwii = "wwii"
    korea = "korea"
    vietnam = "vietnam"
    gulf_war = "gulf_war"
    iraq_afghanistan = "iraq_afghanistan"
    other = "other"


#: chronological order for timeline plots (excludes "other")
CONFLICT_ORDER: list[str] = [c.value for c in Conflict if c is not Conflict.other]


class Party(str, Enum):
    """Political party of the speaker (speeches only)."""

    democratic = "democratic"
    republican = "republican"
    whig = "whig"
    other = "other"


class Rights(str, Enum):
    """Copyright status of a document's text."""

    public_domain = "public_domain"
    copyrighted_excerpt = "copyrighted_excerpt"
    api_terms = "api_terms"


class Split(str, Enum):
    """Dev or test split, assigned per document."""

    dev = "dev"
    test = "test"


class Stance(str, Enum):
    """The passage's position on the war it discusses. Independent of Theme: the same theme
    (e.g. sacrifice_duty) can appear with a pro or a neutral stance.
    Must match codebook.yaml["stances"] (checked by tests/test_schema.py)."""

    pro = "pro"
    anti = "anti"
    neutral = "neutral"
    mixed = "mixed"


class Theme(str, Enum):
    """What the passage says about war (its framing). Must match codebook.yaml["themes"]."""

    justification = "justification"
    glory_patriotism = "glory_patriotism"
    sacrifice_duty = "sacrifice_duty"
    unity_resolve = "unity_resolve"
    peace_reconciliation = "peace_reconciliation"
    anti_war_futility = "anti_war_futility"
    trauma_aftermath = "trauma_aftermath"
    neutral_report = "neutral_report"
    other = "other"


_DOC_ID_RE = re.compile(r"^[a-z0-9]+_[a-z0-9][a-z0-9_\-\.]*$")


class _Strict(BaseModel):
    """Base model that refuses unknown fields and stores enum values as strings."""

    model_config = ConfigDict(extra="forbid", use_enum_values=True)


class Document(_Strict):
    """One whole text (a speech, a poem, a song, a novel, an article)."""

    doc_id: str = Field(description="'{source}_{slug}', deterministic across reruns")
    title: str
    author: str | None = None
    party: Party | None = Field(default=None, description="speaker's party; speeches only")
    genre: Genre
    conflict: Conflict
    year: int = Field(ge=1700, le=2100)
    date: Date | None = None
    source: str
    source_url: str | None = None
    rights: Rights
    text: str = Field(min_length=1)
    n_words: int = Field(ge=1)
    notes: str | None = None

    @field_validator("doc_id")
    @classmethod
    def _check_doc_id(cls, v: str) -> str:
        """Check that doc_id has the form '<source>_<slug>'."""
        if not _DOC_ID_RE.match(v):
            raise ValueError(f"doc_id must be lowercase '{{source}}_{{slug}}', got {v!r}")
        return v

    @model_validator(mode="after")
    def _check_consistency(self) -> Document:
        """Check that doc_id, source, date, year and party agree with each other."""
        if not self.doc_id.startswith(f"{self.source}_"):
            raise ValueError(f"doc_id {self.doc_id!r} must start with source {self.source!r}_")
        if self.date is not None and self.date.year != self.year:
            raise ValueError(f"date {self.date} disagrees with year {self.year}")
        if self.party is not None and self.genre != Genre.speech.value:
            raise ValueError("party is only recorded for speeches")
        return self


class Passage(_Strict):
    """A segment of a Document. Document metadata is copied on so no joins are needed."""

    passage_id: str = Field(description="'{doc_id}::{idx:03d}'")
    doc_id: str
    idx: int = Field(ge=0)
    text: str = Field(min_length=1)
    n_words: int = Field(ge=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    # denormalized from Document
    genre: Genre
    conflict: Conflict
    year: int
    party: Party | None = None
    rights: Rights
    split: Split

    @model_validator(mode="after")
    def _check_ids(self) -> Passage:
        """Check that passage_id agrees with doc_id and idx, and that the offsets are valid."""
        expected = make_passage_id(self.doc_id, self.idx)
        if self.passage_id != expected:
            raise ValueError(f"passage_id should be {expected!r}, got {self.passage_id!r}")
        if self.char_end <= self.char_start:
            raise ValueError("char_end must be greater than char_start")
        return self


class Label(_Strict):
    """One annotator's stance + theme label for one passage (a row in data/labels/*.csv)."""

    passage_id: str
    stance: Stance
    theme: Theme
    secondary_theme: Theme | None = None
    confidence: int = Field(ge=1, le=3)
    annotator: str
    notes: str | None = None

    @field_validator("secondary_theme", "notes", mode="before")
    @classmethod
    def _blank_to_none(cls, v):
        """Change blank cells and pandas NaN to None."""
        return None if v == "" or (isinstance(v, float) and math.isnan(v)) else v  # handles pandas NaN

    @model_validator(mode="after")
    def _check_themes_differ(self) -> Label:
        """Check that secondary_theme is not the same as theme."""
        if self.secondary_theme is not None and self.secondary_theme == self.theme:
            raise ValueError("secondary_theme must differ from theme")
        return self


def make_passage_id(doc_id: str, idx: int) -> str:
    """Make a passage_id of the form '<doc_id>::<idx, 3 digits>'."""
    return f"{doc_id}::{idx:03d}"
