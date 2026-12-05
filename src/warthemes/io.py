"""Validated JSONL / CSV read and write."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import TypeVar

import pandas as pd
from pydantic import BaseModel, ValidationError

from .schema import Document, Label, Passage

M = TypeVar("M", bound=BaseModel)


def write_jsonl(records: Iterable[BaseModel], path: Path, *, unique_key: str | None = None) -> int:
    """Write validated records, one JSON object per line. Returns the count written.

    If unique_key is given (e.g. "doc_id"), duplicate keys raise an error.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            if unique_key is not None:
                key = getattr(rec, unique_key)
                if key in seen:
                    raise ValueError(f"duplicate {unique_key}: {key!r}")
                seen.add(key)
            f.write(rec.model_dump_json() + "\n")
            n += 1
    return n


def read_jsonl(path: Path, model: type[M]) -> Iterator[M]:
    """Yield records from a JSONL file, validating each line. Errors name the line number."""
    with Path(path).open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                yield model.model_validate(json.loads(line))
            except (json.JSONDecodeError, ValidationError) as e:
                raise ValueError(f"{path}:{lineno}: {e}") from e


def read_documents(path: Path) -> list[Document]:
    """Read and validate all Documents from a JSONL file."""
    return list(read_jsonl(path, Document))


def passages_df(path: Path) -> pd.DataFrame:
    """Read and validate all Passages from a JSONL file into a DataFrame."""
    return pd.DataFrame([p.model_dump() for p in read_jsonl(path, Passage)])


def read_label_table(path: Path) -> pd.DataFrame:
    """Raw label sheet (.xlsx or .csv) as strings, blanks as "". Spreadsheet apps can turn
    "2" into 2.0, so whole-number floats are normalized back to "2"."""
    path = Path(path)
    if path.suffix.lower() == ".xlsx":
        df = pd.read_excel(path, sheet_name="labels", dtype=object).fillna("")
        df = df.map(lambda v: str(int(v)) if isinstance(v, float) and v.is_integer() else str(v).strip())
    else:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return df


def read_labels(path: Path) -> pd.DataFrame:
    """Read an annotator or gold sheet (.xlsx or .csv), validating every row.
    Extra columns (e.g. the `text` column on labeling sheets) are ignored."""
    df = read_label_table(path)
    rows = []
    for i, row in enumerate(df.to_dict("records"), start=2):  # +1 header, +1 one-based
        if not row.get("stance") and not row.get("theme"):
            continue  # unlabeled row in a template
        row = {k: v for k, v in row.items() if k in Label.model_fields}
        try:
            rows.append(Label.model_validate(row).model_dump())
        except ValidationError as e:
            raise ValueError(f"{path}:{i}: {e}") from e
    return pd.DataFrame(rows, columns=list(Label.model_fields))
