import json

import pandas as pd
import pytest

from warthemes.llm import load_prompt
from warthemes.llm_classify import (
    OUTPUT_SCHEMA,
    PROMPT_PATH,
    Run,
    agent_task,
    collect_labels,
    make_batches,
    parse_response,
    prepare_run,
    render_prompt,
    run_api,
)
from warthemes.schema import Stance, Theme


def test_batches_cover_everything_once_and_are_balanced():
    """Batches cover everything once and are balanced."""
    ids = [f"presidency_{d}::{i:03d}" for d in range(7) for i in range(9)]
    batches = make_batches(ids, batch_size=25, seed=1)
    flat = [i for b in batches for i in b]
    assert sorted(flat) == sorted(ids) and len(batches) == 3
    assert max(map(len, batches)) - min(map(len, batches)) <= 1
    assert batches == make_batches(list(reversed(ids)), 25, seed=1)  # deterministic


def test_prompt_hides_passage_ids_and_fills_everything():
    """Prompt hides passage ids and fills everything."""
    prompt, ids = render_prompt(load_prompt(PROMPT_PATH), "CODEBOOK TEXT", ["first passage", "second"])
    assert ids == ["p01", "p02"]
    assert "CODEBOOK TEXT" in prompt and '<passage id="p02">\nsecond\n</passage>' in prompt
    assert "{codebook}" not in prompt and "{passages}" not in prompt and "presidency_" not in prompt


def test_schema_matches_enums():
    """The response JSON schema allows exactly the stance and theme values in schema.py."""
    item = OUTPUT_SCHEMA["properties"]["labels"]["items"]["properties"]
    assert item["stance"]["enum"] == [s.value for s in Stance]
    assert set(item["secondary_theme"]["enum"]) == {t.value for t in Theme} | {""}


def _answer(ids, **over):
    """Make a valid response JSON that labels every id, with `over` replacing fields."""
    return json.dumps(
        {
            "labels": [
                {
                    "id": i,
                    "rationale": "r",
                    "stance": "pro",
                    "theme": "justification",
                    "secondary_theme": "",
                    "confidence": 2,
                    **over,
                }
                for i in ids
            ]
        }
    )


def test_parse_response_maps_ids_and_catches_problems():
    """Parse response maps ids and catches problems."""
    id_map = {"p01": "presidency_1::000", "p02": "presidency_2::004"}
    rows = parse_response(_answer(["p01", "p02"], secondary_theme="justification"), id_map)
    assert [r["passage_id"] for r in rows] == ["presidency_1::000", "presidency_2::004"]
    assert rows[0]["secondary_theme"] == ""  # repeat of the theme is dropped
    assert parse_response("```json\n" + _answer(["p01", "p02"]) + "\n```", id_map)
    with pytest.raises(ValueError, match="missing ids"):
        parse_response(_answer(["p01"]), id_map)
    with pytest.raises(ValueError, match="duplicate"):
        parse_response(_answer(["p01", "p02", "p02"]), id_map)
    with pytest.raises(ValueError, match="schema"):
        parse_response(_answer(["p01", "p02"], stance="hawkish"), id_map)


def test_run_end_to_end_with_fake_api(tmp_path):
    """Run end to end with fake api."""
    passages = pd.DataFrame(
        {"passage_id": [f"presidency_{i}::000" for i in range(5)], "text": [f"text {i}" for i in range(5)]}
    )
    run = Run("t", root=tmp_path)
    assert prepare_run(run, passages, method="api", batch_size=2, seed=0) == 3
    with pytest.raises(FileExistsError):
        prepare_run(run, passages, method="api")
    m = run.manifest
    assert m["n_passages"] == 5 and m["model"] == "claude-opus-5-5" and m["codebook_version"]

    seen = []

    def fake(prompt, model, cfg):
        """Stand-in for the API: record the call and label every passage in the prompt."""
        seen.append((model, cfg["effort"]))
        ids = [line.split('"')[1] for line in prompt.splitlines() if line.startswith("<passage id=")]
        return _answer(ids)

    assert run_api(run, call=fake, log=lambda *_: None) == 3
    assert run_api(run, call=fake, log=lambda *_: None) == 0  # nothing pending: resumable
    labels, problems = collect_labels(run)
    assert problems == [] and sorted(labels.passage_id) == sorted(passages.passage_id)
    assert seen[0] == ("claude-opus-5-5", "medium")


def test_agent_run_reports_missing_batches(tmp_path):
    """Agent run reports missing batches."""
    passages = pd.DataFrame({"passage_id": ["presidency_1::000", "presidency_2::000"], "text": ["a", "b"]})
    run = Run("a", root=tmp_path)
    prepare_run(run, passages, method="agent", batch_size=1, seed=0)
    task = agent_task(run, "batch_000")
    assert str(run.prompt_path("batch_000").resolve()) in task and "Do not open" in task
    with pytest.raises(ValueError, match="not 'api'"):
        run_api(run, call=lambda *a: "")
    _, problems = collect_labels(run)
    assert len(problems) == 2 and "no response" in problems[0]
