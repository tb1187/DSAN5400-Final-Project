"""Merging freshly loaded documents into the existing corpus, with a safeguard against
silently losing documents (e.g. when the raw HTML cache isn't present on a fresh clone)."""

from __future__ import annotations

from .schema import Document


def merge_source(
    existing: list[Document], source: str, new: list[Document], *, force: bool = False
) -> tuple[list[Document], str | None]:
    """Replace `source`'s documents in `existing` with `new`.

    If `new` has FEWER documents than the corpus already holds for that source, the
    existing documents are kept and a warning is returned instead, unless force=True.
    Returns (merged documents, warning or None).
    """
    others = [d for d in existing if d.source != source]
    old = [d for d in existing if d.source == source]
    if len(new) < len(old) and not force:
        missing = sorted({d.doc_id for d in old} - {d.doc_id for d in new})
        warning = (
            f"{source}: loader returned {len(new)} documents but the corpus has {len(old)}; "
            f"keeping the existing {len(old)}. Missing e.g. {missing[:3]}. "
            "If the raw files aren't downloaded, run the loader's download step; "
            "if you meant to shrink the corpus, rerun with --force."
        )
        return others + old, warning
    return others + new, None
