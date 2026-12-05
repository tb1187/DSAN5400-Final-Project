"""Passage filters.

war_related() decides which passages are worth sending to human labeling. Long speeches
(annual messages especially) cover many topics, and labeling passages about tariffs or
railroads as theme "other" wastes annotator time.

This is a deliberately simple, transparent keyword heuristic: report it in the methods
section ("passages with >= 2 war-related terms"), and check its recall by labeling a
small random sample of the passages it rejects.
"""

from __future__ import annotations

import re

# Generic war vocabulary plus the conflicts' proper nouns. Deliberately excluded because
# they mostly fire on non-war text in presidential speeches:
#   "Union"  -> "State of the Union", "Soviet Union", labor unions
#   "defense"-> budgets, legal defense;  "security" -> Social Security
WAR_TERMS = [
    r"wars?",
    r"warfare",
    r"wartime",
    r"war-time",
    r"troops?",
    r"soldiers?",
    r"sailors?",
    r"marines?",
    r"servicem[ae]n",
    r"servicemembers?",
    r"army",
    r"armies",
    r"navy",
    r"naval",
    r"military",
    r"armed forces",
    r"forces",
    r"enem(?:y|ies)",
    r"battles?",
    r"battlefields?",
    r"combat",
    r"fight(?:s|ing)?",
    r"fought",
    r"invasion",
    r"invade[ds]?",
    r"attack(?:s|ed)?",
    r"aggression",
    r"aggressors?",
    r"bomb(?:s|ing|ed|ers?)?",
    r"casualt(?:y|ies)",
    r"wounded",
    r"killed",
    r"fallen",
    r"veterans?",
    r"rebellion",
    r"rebels?",
    r"insurrection",
    r"insurgen(?:ts?|cy)",
    r"surrender(?:ed)?",
    r"armistice",
    r"cease-?fire",
    r"truce",
    r"victory",
    r"terror(?:ism|ists?)?",
    r"taliban",
    r"al[- ]qa(?:e|i)da",
    r"confedera(?:cy|tes?)",
    r"vietnam(?:ese)?",
    r"viet-nam(?:ese)?",
    r"korea(?:n|ns)?",
    r"iraq(?:i|is)?",
    r"afghan(?:istan|s)?",
    r"kuwait(?:i)?",
    r"saddam",
    r"nazis?",
    r"axis",
    r"hitler",
    r"spain",
    r"cuba(?:n|ns)?",
]

_WAR_RE = re.compile(r"\b(?:" + "|".join(WAR_TERMS) + r")\b", re.IGNORECASE)

MIN_HITS = 2


def war_term_count(text: str) -> int:
    """Count the war-related terms in `text` (case-insensitive, whole words)."""
    return len(_WAR_RE.findall(text))


def war_related(text: str, min_hits: int = MIN_HITS) -> bool:
    """True if the passage contains at least `min_hits` war-related terms."""
    return war_term_count(text) >= min_hits
