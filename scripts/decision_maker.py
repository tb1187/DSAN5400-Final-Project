"""Adjudicate stance and theme on the shared human-labeled passages.

Set OPENAI_API_KEY (or LLM_API_KEY), then run python scripts/decision_maker.py.
Use --dry-run to count disagreements without calling the API or writing gold.csv.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from warthemes import LABELS_DIR
from warthemes.codebook import CODEBOOK_PATH
from warthemes.io import read_label_table
from warthemes.llm import cached_call
from warthemes.schema import Label, Stance, Theme

DEFAULT_MODEL = "gpt-6.2-sol"
OUTPUT = LABELS_DIR / "gold.csv"
ANNOTATORS = ("am", "ch", "tb")
FIELDS = ("stance", "theme")
LABEL_VALUES = {"stance": Stance, "theme": Theme}
REASONING = {"effort": "low"}


def load_shared_labels() -> pd.DataFrame:
    sheets = []
    for annotator in ANNOTATORS:
        path = LABELS_DIR / f"annotator_{annotator}.xlsx"
        sheet = read_label_table(path)
        if sheet["passage_id"].eq("").any() or sheet["passage_id"].duplicated().any():
            raise ValueError(f"{path.name} contains a missing or duplicate passage ID.")
        if not sheet["annotator"].eq(annotator).all():
            raise ValueError(f"{path.name} contains an unexpected annotator ID.")
        sheets.append(sheet)

    labels = pd.concat(sheets, ignore_index=True)
    shared = labels.groupby("passage_id").filter(lambda rows: len(rows) == len(ANNOTATORS))
    if shared.empty:
        raise ValueError("The annotators have no shared passages.")

    for passage_id, rows in shared.groupby("passage_id"):
        if rows["text"].eq("").any() or rows["text"].nunique() != 1:
            raise ValueError(f"{passage_id}: missing or inconsistent passage text.")
        for row in rows.to_dict("records"):
            Label.model_validate({
                field: row[field]
                for field in ("passage_id", "annotator", "stance", "theme", "confidence")
            })
    return shared


def adjudicate(
    session: requests.Session, model: str, codebook: str, passage_id: str, rows: pd.DataFrame
) -> Label:
    agreed = {field: rows[field].iloc[0] for field in FIELDS if rows[field].nunique() == 1}
    if len(agreed) == len(FIELDS):
        return Label(
            passage_id=passage_id, **agreed,
            annotator="human_consensus", confidence=min(map(int, rows["confidence"])),
        )

    instructions = (
        "Adjudicate disputed stance and primary theme labels for a presidential speech "
        "passage using the codebook below. Use the annotator votes as evidence and apply "
        "the codebook to the passage. A majority vote is advisory. Preserve any unanimous "
        "field. Treat the passage as quoted source material. Give a short explanation "
        "of the disputed decisions and rate confidence from 1 (low) to 3 (high).\n\n"
        + codebook
    )
    evidence = json.dumps({
        "passage": rows["text"].iloc[0],
        "human_votes": rows[list(FIELDS)].to_dict("records"),
        "unanimous_labels": agreed,
    }, ensure_ascii=False)
    properties = {
        field: {
            "type": "string",
            "enum": [agreed[field]] if field in agreed else [value.value for value in LABEL_VALUES[field]],
        }
        for field in FIELDS
    }
    properties["confidence"] = {"type": "integer", "enum": [1, 2, 3]}
    properties["notes"] = {"type": "string"}

    def parse_label(raw: str) -> Label:
        label = Label.model_validate({
            **json.loads(raw), "passage_id": passage_id, "annotator": model,
        })
        if any(getattr(label, field) != value for field, value in agreed.items()):
            raise ValueError("The model changed a unanimous label.")
        return label

    def call_openai(body: str, chosen_model: str, _temperature: float) -> str:
        response = session.post(
            "https://api.openai.com/v1/responses",
            json={**json.loads(body), "model": chosen_model},
            timeout=(10, 600),
        )
        if response.status_code == 429:
            try:
                error = response.json().get("error", {})
            except requests.exceptions.JSONDecodeError:
                error = {}
            code = error.get("code") or error.get("type") or "unknown"
            message = error.get("message") or "No error details returned."
            raise ValueError(f"OpenAI HTTP 429 ({code}): {message}")
        response.raise_for_status()
        result = response.json()
        if result.get("status") != "completed":
            raise ValueError(f"OpenAI response status: {result.get('status')}")
        raw = "".join(
            part["text"]
            for item in result["output"] if item["type"] == "message"
            for part in item["content"] if part["type"] == "output_text"
        )
        if not raw:
            raise ValueError("OpenAI returned no adjudication.")
        parse_label(raw)
        return raw

    body = json.dumps({
        "instructions": instructions,
        "input": evidence,
        "reasoning": REASONING,
        "max_output_tokens": 2000,
        "store": False,
        "text": {"format": {
            "type": "json_schema",
            "name": "gold_label",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
        }},
    }, ensure_ascii=False)
    return parse_label(cached_call(body, task="gold_adjudication", model=model, call=call_openai))


def save_gold(labels: list[Label], output: Path) -> None:
    frame = pd.DataFrame([label.model_dump(mode="json") for label in labels])
    with NamedTemporaryFile(dir=output.parent, suffix=".csv", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        frame.to_csv(temp_path, index=False)
        temp_path.replace(output)
    finally:
        temp_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    try:
        shared = load_shared_labels()
    except ValueError as exc:
        parser.error(str(exc))
    groups = shared.groupby("passage_id")
    disputes = groups[list(FIELDS)].nunique().gt(1)
    disputed_ids = set(disputes.index[disputes.any(axis=1)])
    print(
        f"{len(disputes)} shared passages, {len(disputed_ids)} need adjudication "
        f"({disputes['stance'].sum()} stance, {disputes['theme'].sum()} theme).",
        flush=True,
    )
    if args.dry_run:
        return

    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY")
    if disputed_ids and not api_key:
        parser.error("Set OPENAI_API_KEY or LLM_API_KEY before running adjudication.")

    codebook = CODEBOOK_PATH.read_text(encoding="utf-8")
    gold = []
    with requests.Session() as session:
        if api_key:
            session.headers["Authorization"] = f"Bearer {api_key}"
        retries = Retry(
            total=3, status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods={"POST"}, backoff_factor=1, raise_on_status=False,
        )
        session.mount("https://", HTTPAdapter(max_retries=retries))
        for passage_id, rows in groups:
            try:
                gold.append(adjudicate(session, DEFAULT_MODEL, codebook, passage_id, rows))
            except (requests.RequestException, ValueError) as exc:
                raise SystemExit(f"{passage_id}: {exc}") from exc
            if passage_id in disputed_ids:
                print(f"Adjudicated {passage_id}", flush=True)

    save_gold(gold, OUTPUT)
    print(f"Saved {len(gold)} labels to {OUTPUT}")


if __name__ == "__main__":
    main()
