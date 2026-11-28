"""Vectorizers: list of passages -> (n_passages, dim) array.

All vectorizers share one signature so the experiment can swap them freely:

    vectorize(passages: list[Passage], cfg: dict) -> np.ndarray

`cfg` is the matching entry from config/experiment.yaml["vectorizers"].
"""

from .embed import vectorize as embed
from .llm_theme import vectorize as llm_theme
from .tfidf import vectorize as tfidf

VECTORIZERS = {"tfidf": tfidf, "embed": embed, "llm_theme": llm_theme}
