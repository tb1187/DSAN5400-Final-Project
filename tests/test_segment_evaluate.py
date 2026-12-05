import numpy as np

from warthemes.evaluate import cluster_composition, precision_at_k, theme_vs_genre
from warthemes.schema import Document
from warthemes.segment import (
    SegmentConfig,
    assign_split,
    assign_splits,
    segment_all,
    segment_document,
)


def doc(genre: str, text: str, doc_id: str = "gutenberg_test") -> Document:
    return Document(doc_id=doc_id, title="t", genre=genre, conflict="wwi", year=1917,
                    source="gutenberg", rights="public_domain", text=text,
                    n_words=len(text.split()))


PARA = " ".join(["word"] * 100)


def test_short_poem_kept_whole_even_below_min_words():
    ps = segment_document(doc("poem", "In Flanders fields\nthe poppies blow"), SegmentConfig())
    assert len(ps) == 1 and ps[0].text.startswith("In Flanders")


def test_prose_chunks_respect_max_words_and_offsets():
    text = "\n\n".join([PARA] * 12)  # 1200 words
    d = doc("novel", text)
    cfg = SegmentConfig(target_words=250, max_words=400)
    ps = segment_document(d, cfg)
    assert len(ps) > 1
    for p in ps:
        assert p.n_words <= cfg.max_words
        assert d.text[p.char_start:p.char_end] == p.text
    assert len({p.split for p in ps}) == 1  # one split per document


def test_oversized_paragraph_split_on_sentences():
    text = " ".join(["This is a sentence of words."] * 150)  # ~900 words, no blank lines
    ps = segment_document(doc("speech", text, "gutenberg_s"), SegmentConfig())
    assert len(ps) >= 3 and all(p.n_words <= 400 for p in ps)


def test_max_passages_per_doc_cap():
    text = "\n\n".join([PARA] * 100)
    ps = segment_document(doc("novel", text), SegmentConfig(max_passages_per_doc=5))
    assert len(ps) == 5 and [p.idx for p in ps] == list(range(5))


def test_split_is_deterministic_and_roughly_balanced():
    ids = [f"gutenberg_{i}" for i in range(2000)]
    splits = [assign_split(i, 0.5, 42) for i in ids]
    assert splits == [assign_split(i, 0.5, 42) for i in ids]
    assert 0.45 < sum(s == "test" for s in splits) / len(splits) < 0.55


def test_theme_vs_genre_prefers_theme_aligned_clusters():
    themes = np.array(["a", "a", "b", "b"])
    genres = np.array(["poem", "song", "poem", "song"])
    by_theme = theme_vs_genre([0, 0, 1, 1], themes, genres)
    by_genre = theme_vs_genre([0, 1, 0, 1], themes, genres)
    assert by_theme["theme_minus_genre_nmi"] > 0 > by_genre["theme_minus_genre_nmi"]


def test_precision_at_k_excludes_same_doc():
    X = np.array([[1, 0], [1, 0.01], [0, 1], [0.01, 1]], dtype=float)
    labels = np.array(["a", "a", "b", "b"])
    assert precision_at_k(X, labels, k=1) == 1.0
    # if neighbors from the same doc are excluded, the nearest remaining one is the other theme
    assert precision_at_k(X, labels, k=1, exclude_same_doc=["d1", "d1", "d2", "d2"]) == 0.0


def test_cluster_composition_entropy():
    comp = cluster_composition([0, 0, 1, 1], ["poem", "poem", "poem", "song"])
    assert comp.loc[0, "entropy_norm"] == 0
    assert np.isclose(comp.loc[1, "entropy_norm"], 1)


def test_assign_splits_balances_passages_within_each_stratum():
    # one long document plus many short ones, in two conflicts
    counts = {"gutenberg_long": 40, **{f"gutenberg_s{i}": 5 for i in range(10)},
              **{f"gutenberg_k{i}": 8 for i in range(6)}}
    strata = {d: ("a" if not d.startswith("gutenberg_k") else "b") for d in counts}
    splits = assign_splits(counts, strata, test_fraction=0.5, seed=42)
    for stratum in ("a", "b"):
        dev = sum(n for d, n in counts.items() if strata[d] == stratum and splits[d] == "dev")
        test = sum(n for d, n in counts.items() if strata[d] == stratum and splits[d] == "test")
        assert abs(dev - test) <= max(n for d, n in counts.items() if strata[d] == stratum)
    assert splits == assign_splits(counts, strata, 0.5, 42)  # deterministic


def test_segment_all_one_split_per_document_and_both_splits_used():
    docs = [doc("novel", "\n\n".join([PARA] * k), f"gutenberg_d{k}") for k in range(1, 9)]
    ps = list(segment_all(docs, SegmentConfig()))
    by_doc = {}
    for p in ps:
        by_doc.setdefault(p.doc_id, set()).add(p.split)
    assert all(len(s) == 1 for s in by_doc.values())
    assert {p.split for p in ps} == {"dev", "test"}
