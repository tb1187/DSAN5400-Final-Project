import pytest
import yaml

from warthemes import CONFIG_DIR
from warthemes.io import read_jsonl, write_jsonl
from warthemes.schema import CONFLICT_ORDER, Document, Label, Passage, Stance, Theme


def make_doc(**overrides) -> Document:
    base = dict(  # noqa: C408
        doc_id="presidency_wilson-1917-04-02",
        title="War Message",
        author="Woodrow Wilson",
        genre="speech",
        conflict="wwi",
        year=1917,
        date="1917-04-02",
        source="presidency",
        rights="public_domain",
        text="Gentlemen of the Congress.",
        n_words=4,
    )
    return Document(**{**base, **overrides})


def test_valid_document():
    assert make_doc().genre == "speech"


@pytest.mark.parametrize(
    "overrides",
    [
        {"conflict": "WW1"},                    # not in enum
        {"genre": "essay"},                     # not in enum
        {"doc_id": "Presidency_Wilson"},        # uppercase
        {"doc_id": "gutenberg_x"},              # prefix doesn't match source
        {"date": "1918-01-01"},                 # date disagrees with year
        {"extra_field": 1},                     # extra fields forbidden
        {"genre": "song", "party": "democratic"},  # party only for speeches
        {"party": "federalist"},                # not in enum
    ],
)
def test_invalid_document(overrides):
    with pytest.raises(ValueError):
        make_doc(**overrides)


def test_passage_id_must_match():
    kw = dict(doc_id="presidency_x", idx=3, text="t", n_words=1, char_start=0, char_end=1,  # noqa: C408
              genre="speech", conflict="wwi", year=1917, rights="public_domain", split="dev")
    Passage(passage_id="presidency_x::003", **kw)
    with pytest.raises(ValueError):
        Passage(passage_id="presidency_x::3", **kw)


def test_speech_with_party():
    assert make_doc(party="democratic").party == "democratic"


def test_label_blank_secondary_ok_and_same_theme_rejected():
    Label(passage_id="a::000", stance="pro", theme="justification", secondary_theme="",
          confidence=2, annotator="tb")
    with pytest.raises(ValueError):
        Label(passage_id="a::000", stance="pro", theme="justification",
              secondary_theme="justification", confidence=2, annotator="tb")


def test_label_requires_valid_stance():
    with pytest.raises(ValueError):
        Label(passage_id="a::000", theme="justification", confidence=2, annotator="tb")
    with pytest.raises(ValueError):
        Label(passage_id="a::000", stance="positive", theme="justification", confidence=2, annotator="tb")


def test_read_labels_ignores_text_column_and_blank_rows(tmp_path):
    from warthemes.io import read_labels
    p = tmp_path / "annotator_tb.csv"
    p.write_text(
        "passage_id,stance,theme,secondary_theme,confidence,annotator,notes,text\n"
        'a::000,pro,justification,,3,tb,,"We did not seek this war."\n'
        "a::001,,,,,tb,,unlabeled\n"
    )
    df = read_labels(p)
    assert list(df["passage_id"]) == ["a::000"] and "text" not in df.columns


def test_codebook_matches_enums():
    codebook = yaml.safe_load((CONFIG_DIR / "codebook.yaml").read_text())
    assert set(codebook["themes"]) == {t.value for t in Theme}
    assert set(codebook["stances"]) == {s.value for s in Stance}


def test_conflict_order_is_chronological_and_excludes_other():
    assert CONFLICT_ORDER[0] == "civil_war" and CONFLICT_ORDER[-1] == "iraq_afghanistan"
    assert "other" not in CONFLICT_ORDER


def test_jsonl_roundtrip_and_duplicates(tmp_path):
    p = tmp_path / "docs.jsonl"
    write_jsonl([make_doc()], p, unique_key="doc_id")
    assert list(read_jsonl(p, Document)) == [make_doc()]
    with pytest.raises(ValueError):
        write_jsonl([make_doc(), make_doc()], p, unique_key="doc_id")


def test_read_jsonl_reports_line_number(tmp_path):
    p = tmp_path / "bad.jsonl"
    write_jsonl([make_doc()], p)
    p.write_text(p.read_text() + '{"doc_id": "broken"}\n')
    with pytest.raises(ValueError, match=":2:"):
        list(read_jsonl(p, Document))
