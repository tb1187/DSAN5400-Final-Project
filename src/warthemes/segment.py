"""Genre-aware segmentation of Documents into Passages."""

from __future__ import annotations

import hashlib
import random
import re
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from .schema import Document, Passage, Split, make_passage_id


@dataclass
class SegmentConfig:
    """Segmentation settings (see config/experiment.yaml, section segmentation)."""

    min_words: int = 40
    target_words: int = 250
    max_words: int = 400
    whole_text_genres: tuple[str, ...] = ("poem", "song")
    max_passages_per_doc: int = 30
    test_fraction: float = 0.5
    seed: int = 42


_BLOCK_RE = re.compile(r"\n\s*\n")  # paragraph / stanza boundary


def _blocks(text: str) -> list[tuple[int, int]]:
    """(start, end) character spans of paragraphs/stanzas, in order."""
    spans, pos = [], 0
    for m in _BLOCK_RE.finditer(text):
        if m.start() > pos:
            spans.append((pos, m.start()))
        pos = m.end()
    if pos < len(text):
        spans.append((pos, len(text)))
    return [(s, e) for s, e in spans if text[s:e].strip()]


def _sentence_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Split one oversized block into sentence spans (used only when a block > max_words)."""
    spans, pos = [], start
    for m in re.finditer(r"(?<=[.!?])\s+", text[start:end]):
        cut = start + m.start()
        if cut > pos:
            spans.append((pos, cut))
        pos = start + m.end()
    if pos < end:
        spans.append((pos, end))
    return spans


def _wc(text: str, s: int, e: int) -> int:
    """Count the words in text[s:e]."""
    return len(text[s:e].split())


def chunk_spans(text: str, cfg: SegmentConfig) -> list[tuple[int, int]]:
    """Greedily merge paragraph blocks up to ~target_words, never exceeding max_words.
    Blocks longer than max_words are split on sentences."""
    units: list[tuple[int, int]] = []
    for s, e in _blocks(text):
        units.extend(_sentence_spans(text, s, e) if _wc(text, s, e) > cfg.max_words else [(s, e)])

    chunks: list[tuple[int, int]] = []
    cur_s, cur_e, cur_n = None, None, 0
    for s, e in units:
        n = _wc(text, s, e)
        if cur_s is not None and (cur_n >= cfg.target_words or cur_n + n > cfg.max_words):
            chunks.append((cur_s, cur_e))
            cur_s, cur_n = None, 0
        if cur_s is None:
            cur_s = s
        cur_e, cur_n = e, cur_n + n
    if cur_s is not None:
        # merge a short tail into the previous chunk if it fits
        if chunks and cur_n < cfg.min_words and _wc(text, chunks[-1][0], cur_e) <= cfg.max_words:
            chunks[-1] = (chunks[-1][0], cur_e)
        else:
            chunks.append((cur_s, cur_e))
    return chunks


def _doc_hash(doc_id: str, seed: int) -> float:
    """Map a doc_id to a repeatable number in [0, 1), for the dev/test split."""
    h = hashlib.sha256(f"{seed}:{doc_id}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def assign_split(doc_id: str, test_fraction: float, seed: int) -> Split:
    """Independent per-document coin flip. Kept for reference; segment_all uses the
    conflict-stratified assign_splits below, which balances far better on small corpora."""
    return Split.test if _doc_hash(doc_id, seed) < test_fraction else Split.dev


def assign_splits(
    doc_passage_counts: dict[str, int],
    doc_strata: dict[str, str],
    test_fraction: float,
    seed: int,
) -> dict[str, Split]:
    """Document-level dev/test split, stratified by `doc_strata` (e.g. conflict) and
    balanced on PASSAGE counts.

    Within each stratum, documents are visited in a fixed pseudo-random order (hash of
    seed + doc_id) and each goes to whichever split is furthest below its target share of
    passages. All passages of a document share its split.

    Note: adding or removing documents can move others between splits. Freeze the split
    (and the gold labels drawn from it) once the corpus is final.
    """
    by_stratum: dict[str, list[str]] = defaultdict(list)
    for doc_id in doc_passage_counts:
        by_stratum[doc_strata[doc_id]].append(doc_id)

    out: dict[str, Split] = {}
    for doc_ids in by_stratum.values():
        totals = {Split.dev: 0, Split.test: 0}
        target = {Split.dev: 1 - test_fraction, Split.test: test_fraction}
        for doc_id in sorted(doc_ids, key=lambda d: (_doc_hash(d, seed), d)):
            # pick the split whose (passages so far / target share) is lowest; ties -> dev
            split = min(
                totals, key=lambda s: (totals[s] / target[s] if target[s] else float("inf"), s != Split.dev)
            )
            out[doc_id] = split
            totals[split] += doc_passage_counts[doc_id]
    return out


def segment_document(doc: Document, cfg: SegmentConfig, split: Split | None = None) -> list[Passage]:
    """Segment one document. `split` defaults to the per-document coin flip; segment_all
    passes the stratified split instead."""
    text = doc.text
    if doc.genre in cfg.whole_text_genres and doc.n_words <= cfg.max_words:
        spans = [(0, len(text))]
    else:
        spans = chunk_spans(text, cfg)

    # whole-text genres (a short poem/song) are kept even if under min_words
    if doc.genre not in cfg.whole_text_genres:
        spans = [(s, e) for s, e in spans if _wc(text, s, e) >= cfg.min_words]

    if len(spans) > cfg.max_passages_per_doc:
        rng = random.Random(f"{cfg.seed}:{doc.doc_id}")
        spans = sorted(rng.sample(spans, cfg.max_passages_per_doc))

    if split is None:
        split = assign_split(doc.doc_id, cfg.test_fraction, cfg.seed)
    passages = []
    for idx, (s, e) in enumerate(spans):
        # trim whitespace but keep char offsets pointing into the original text
        raw = text[s:e]
        s += len(raw) - len(raw.lstrip())
        e -= len(raw) - len(raw.rstrip())
        chunk = text[s:e]
        passages.append(
            Passage(
                passage_id=make_passage_id(doc.doc_id, idx),
                doc_id=doc.doc_id,
                idx=idx,
                text=chunk,
                n_words=len(chunk.split()),
                char_start=s,
                char_end=e,
                genre=doc.genre,
                conflict=doc.conflict,
                year=doc.year,
                party=doc.party,
                rights=doc.rights,
                split=split,
            )
        )
    return passages


def segment_all(docs: Iterable[Document], cfg: SegmentConfig) -> Iterator[Passage]:
    """Segment every document, with a dev/test split stratified by conflict and genre."""
    docs = list(docs)
    segmented = {d.doc_id: segment_document(d, cfg, split=Split.dev) for d in docs}
    splits = assign_splits(
        {doc_id: len(ps) for doc_id, ps in segmented.items()},
        {d.doc_id: f"{d.conflict}|{d.genre}" for d in docs},
        cfg.test_fraction,
        cfg.seed,
    )
    for d in docs:
        for p in segmented[d.doc_id]:
            yield p.model_copy(update={"split": splits[d.doc_id]})
