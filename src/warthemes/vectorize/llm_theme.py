"""LLM theme abstraction: passage -> 1-3 theme statements -> embeddings.

This is the condition the experiment is testing.
"""

from __future__ import annotations

import numpy as np

from ..schema import Passage


def theme_statements(passage: Passage, template: str) -> list[str]:
    """TODO(owner): llm.cached_call(template, task="theme_statements", passage=passage.text),
    parse the JSON list, and fall back gracefully on malformed output (log it, retry once)."""
    raise NotImplementedError


def vectorize(passages: list[Passage], cfg: dict) -> np.ndarray:
    """TODO(owner): get statements for each passage, embed each statement with
    cfg["embed_model"], and mean-pool per passage (one vector per passage).
    Also save the statements to the run folder; they're useful in the write-up."""
    raise NotImplementedError
