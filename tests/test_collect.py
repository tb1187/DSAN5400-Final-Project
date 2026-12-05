from warthemes.collect import merge_source
from warthemes.schema import Document


def d(doc_id: str, source: str = "presidency") -> Document:
    """Make a minimal valid Document for `source`."""
    return Document(
        doc_id=f"{source}_{doc_id}",
        title="t",
        genre="speech",
        conflict="wwi",
        year=1917,
        source=source,
        rights="public_domain",
        text="x",
        n_words=1,
    )


EXISTING = [d("1"), d("2"), d("3"), d("a", "gutenberg")]


def test_empty_load_keeps_existing_documents():
    """Empty load keeps existing documents."""
    merged, warning = merge_source(EXISTING, "presidency", [])
    assert warning and "keeping the existing 3" in warning
    assert sorted(x.doc_id for x in merged) == sorted(x.doc_id for x in EXISTING)


def test_partial_load_keeps_existing_documents():
    """Partial load keeps existing documents."""
    merged, warning = merge_source(EXISTING, "presidency", [d("1")])
    assert warning and len([x for x in merged if x.source == "presidency"]) == 3


def test_force_allows_shrinking():
    """With force=True, a smaller load replaces the source's documents."""
    merged, warning = merge_source(EXISTING, "presidency", [d("1")], force=True)
    assert warning is None
    assert sorted(x.doc_id for x in merged) == ["gutenberg_a", "presidency_1"]


def test_same_or_more_documents_replaces_and_leaves_other_sources():
    """Same or more documents replaces and leaves other sources."""
    new = [d("1"), d("2"), d("3"), d("4")]
    merged, warning = merge_source(EXISTING, "presidency", new)
    assert warning is None
    assert sorted(x.doc_id for x in merged) == ["gutenberg_a"] + [f"presidency_{i}" for i in "1234"]
