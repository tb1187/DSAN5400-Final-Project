"""The codebook's examples must stay trustworthy: verbatim, from dev, validly labeled."""

import json

import pytest

from warthemes import PASSAGES_PATH
from warthemes.codebook import excerpt_matches, iter_examples, load_codebook
from warthemes.schema import Stance, Theme

CODEBOOK = load_codebook()
EXAMPLES = list(iter_examples(CODEBOOK))
PASSAGES = (
    {json.loads(l)["passage_id"]: json.loads(l) for l in PASSAGES_PATH.open()}
    if PASSAGES_PATH.exists()
    else {}
)
needs_corpus = pytest.mark.skipif(not PASSAGES, reason="data/passages.jsonl not built")


def test_every_stance_and_theme_has_an_example():
    """Every stance and theme has an example."""
    for section in ("stances", "themes"):
        for key, entry in CODEBOOK[section].items():
            assert entry.get("examples"), f"{section}.{key} has no examples"


def test_example_labels_are_valid():
    """Each codebook example has a valid stance, theme and secondary theme, and a 'why'."""
    for ex in EXAMPLES:
        Stance(ex["stance"])
        Theme(ex["theme"])
        if ex.get("secondary_theme"):
            assert Theme(ex["secondary_theme"]) != Theme(ex["theme"])
        assert ex.get("why"), f"{ex['passage_id']} needs a 'why'"


def test_examples_sit_under_the_matching_category():
    """Examples sit under the matching category."""
    for key, entry in CODEBOOK["stances"].items():
        assert all(ex["stance"] == key for ex in entry["examples"])
    for key, entry in CODEBOOK["themes"].items():
        assert all(ex["theme"] == key for ex in entry["examples"])


def test_same_passage_labeled_consistently():
    """A passage that is an example more than once has the same labels each time."""
    seen = {}
    for ex in EXAMPLES:
        labels = (ex["stance"], ex["theme"])
        # the same passage may appear twice only with an excerpt-specific reason; flag it
        if ex["passage_id"] in seen and seen[ex["passage_id"]] != labels:
            pytest.fail(f"{ex['passage_id']} has conflicting labels {seen[ex['passage_id']]} vs {labels}")
        seen[ex["passage_id"]] = labels


@needs_corpus
def test_examples_are_verbatim_from_dev_passages():
    """Examples are verbatim from dev passages."""
    for ex in EXAMPLES:
        p = PASSAGES.get(ex["passage_id"])
        assert p is not None, f"{ex['passage_id']} not in passages.jsonl"
        assert p["split"] == "dev", f"{ex['passage_id']} is in {p['split']}, examples must come from dev"
        assert excerpt_matches(ex["excerpt"], p["text"]), f"excerpt for {ex['passage_id']} isn't verbatim"


def test_excerpt_matching():
    """excerpt_matches() ignores whitespace, accepts [...] gaps and requires the correct order."""
    text = "We will not tire.\n\nWe will not falter; and we will not fail."
    assert excerpt_matches("We will not tire. We will not falter;", text)
    assert excerpt_matches("We will not tire. [...] we will not fail.", text)
    assert not excerpt_matches("we will not fail. [...] We will not tire.", text)  # order matters
    assert not excerpt_matches("We will never tire.", text)
