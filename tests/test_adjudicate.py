import pandas as pd
import pytest

from warthemes.adjudicate import (
    build_gold,
    disputes,
    read_decisions,
    shared_passages,
    sheet_has_decisions,
    write_adjudication_sheet,
)


def _labels():
    """Three annotators' labels on shared passages: some unanimous, some disputed."""
    rows = []
    votes = {  # passage -> {annotator: (stance, theme, secondary, confidence, notes)}
        "presidency_1::001": {a: ("pro", "justification", "", "3", "") for a in ("am", "ch", "tb")},
        "presidency_1::002": {
            "am": ("pro", "unity_resolve", "", "2", ""),
            "ch": ("pro", "justification", "", "3", "hm"),
            "tb": ("neutral", "unity_resolve", "", "2", ""),
        },
        "presidency_1::003": {
            "am": ("anti", "anti_war_futility", "", "3", ""),
            "ch": ("anti", "anti_war_futility", "", "2", ""),
            "tb": ("anti", "peace_reconciliation", "", "1", ""),
        },
        "presidency_1::004": {"am": ("pro", "justification", "", "3", "")},  # not shared
    }
    for pid, by in votes.items():
        for a, (s, t, sec, c, n) in by.items():
            rows.append(
                {
                    "passage_id": pid,
                    "text": f"text of {pid}",
                    "stance": s,
                    "theme": t,
                    "secondary_theme": sec,
                    "confidence": c,
                    "notes": n,
                    "annotator": a,
                }
            )
    return pd.DataFrame(rows)


def test_shared_and_disputes():
    """Shared passages are found, and only the disputed ones get majority-vote summaries."""
    shared = shared_passages(_labels())
    assert shared["passage_id"].nunique() == 3
    table = disputes(shared).set_index("passage_id")
    assert list(table.index) == ["presidency_1::002", "presidency_1::003"]
    assert table.at["presidency_1::002", "disputed"] == "stance, theme"
    assert table.at["presidency_1::002", "stance_majority"] == "pro (2-1)"
    assert table.at["presidency_1::003", "agreed_stance"] == "anti"
    assert "ch: hm" in table.at["presidency_1::002", "annotator_notes"]


def test_incomplete_shared_label_is_rejected():
    """Incomplete shared label is rejected."""
    labels = _labels()
    labels.loc[0, "stance"] = ""
    with pytest.raises(ValueError, match="incomplete"):
        shared_passages(labels)


def test_sheet_round_trip_and_gold(tmp_path):
    """Sheet round trip and gold."""
    shared = shared_passages(_labels())
    path = tmp_path / "adjudication.xlsx"
    write_adjudication_sheet(disputes(shared), path, recall_ids={"presidency_1::003"})
    assert not sheet_has_decisions(path)

    decisions = read_decisions(path)
    assert decisions.at["presidency_1::003", "final_stance"] == "anti"  # agreed field pre-filled
    gold, problems = build_gold(shared, decisions)
    assert len(problems) == 2 and all("fill in" in p for p in problems)

    decisions.loc["presidency_1::002", ["final_stance", "final_theme", "confidence", "rationale"]] = [
        "neutral",
        "unity_resolve",
        "2",
        "no position on the war itself",
    ]
    decisions.loc["presidency_1::003", ["final_theme", "confidence", "rationale"]] = [
        "anti_war_futility",
        "3",
        "argues the war is not worth it",
    ]
    gold, problems = build_gold(shared, decisions, recall_ids={"presidency_1::003"})
    assert problems == []
    g = gold.set_index("passage_id")
    assert g.at["presidency_1::001", "annotator"] == "consensus"
    assert g.at["presidency_1::001", "confidence"] == "3"
    assert g.at["presidency_1::002", "went_with_majority"] == "no"  # stance overruled 2-1
    assert g.at["presidency_1::002", "resolution"] == "discussed"
    assert g.at["presidency_1::003", "went_with_majority"] == "yes"
    assert g.at["presidency_1::003", "resolution"] == "majority_vote"
    assert g.at["presidency_1::003", "annotator"] == "majority"
    assert g.at["presidency_1::001", "resolution"] == "unanimous"
    assert g.at["presidency_1::003", "recall_check"] == "yes"
    assert g.at["presidency_1::002", "notes"] == "no position on the war itself"


def test_invalid_decision_is_reported():
    """A decision with a secondary theme equal to the main theme is reported as a problem."""
    shared = shared_passages(_labels())
    decisions = pd.DataFrame(
        {
            "final_stance": ["pro", "anti"],
            "final_theme": ["unity_resolve", "anti_war_futility"],
            "final_secondary_theme": ["unity_resolve", ""],
            "confidence": ["2", "3"],
            "rationale": ["x", "y"],
            "codebook_change": ["", ""],
        },
        index=pd.Index(["presidency_1::002", "presidency_1::003"], name="passage_id"),
    )
    _, problems = build_gold(shared, decisions)
    assert len(problems) == 1 and "presidency_1::002" in problems[0]


def test_typed_decision_protects_sheet(tmp_path):
    """A sheet with a typed decision is detected, so `make` does not overwrite it."""
    from openpyxl import load_workbook

    shared = shared_passages(_labels())
    path = tmp_path / "adjudication.xlsx"
    write_adjudication_sheet(disputes(shared), path)
    wb = load_workbook(path)
    ws = wb["adjudication"]
    col = [c.value for c in ws[1]].index("rationale") + 1
    ws.cell(row=2, column=col, value="decided")
    wb.save(path)
    assert sheet_has_decisions(path)
