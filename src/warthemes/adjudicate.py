"""Settle annotator disagreements by group discussion and build gold.csv.

1. `disputes()` finds the shared passages where the annotators' stance or theme differ.
2. `write_adjudication_sheet()` writes them to an .xlsx form: the passage, everyone's votes
   and notes, and yellow cells for the group's decision and the reason for it.
3. After the meeting, `build_gold()` combines the unanimous passages with the decisions
   from the sheet and returns gold labels, each marked unanimous, majority_vote (every
   disputed field had a 2-1 majority and the decision followed it) or discussed (a three-way
   split, or the group overruled the majority).

No model is involved: every gold label is either unanimous or decided by the group.
"""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill

from .io import read_label_table
from .labelsheet import (
    HEADER_FILL,
    INPUT_FILL,
    READONLY_FILL,
    _add_codebook_tab,
    _dropdown,
    _row_height,
)
from .schema import Label, Stance, Theme

logger = logging.getLogger(__name__)

FIELDS = ("stance", "theme")
SHEET = "adjudication"
DECISION_COLUMNS = [
    "final_stance",
    "final_theme",
    "final_secondary_theme",
    "confidence",
    "rationale",
    "codebook_change",
]
GOLD_COLUMNS = [
    "passage_id",
    "stance",
    "theme",
    "secondary_theme",
    "confidence",
    "annotator",
    "notes",
    "resolution",
    "went_with_majority",
    "recall_check",
]
AGREED_FILL = PatternFill("solid", fgColor="E2EFDA")  # green: everyone agreed; pre-filled


def load_annotations(paths: list[Path]) -> pd.DataFrame:
    """All annotator sheets as one long table of strings."""
    frames = []
    for path in paths:
        sheet = read_label_table(path)
        if sheet["passage_id"].duplicated().any():
            raise ValueError(f"{Path(path).name}: duplicate passage_id")
        frames.append(sheet)
    return pd.concat(frames, ignore_index=True)


def shared_passages(labels: pd.DataFrame) -> pd.DataFrame:
    """Rows for passages labeled by every annotator, validated against the Label schema."""
    n = labels["annotator"].nunique()
    shared = labels.groupby("passage_id").filter(lambda g: len(g) == n and g["annotator"].nunique() == n)
    if shared.empty:
        raise ValueError("no passage was labeled by every annotator")
    # a secondary theme equal to the theme adds nothing; treat it as blank rather than fail
    same = shared["secondary_theme"].ne("") & shared["secondary_theme"].eq(shared["theme"])
    for row in shared[same].to_dict("records"):
        logger.warning(f"{row['annotator']} {row['passage_id']}: secondary_theme repeats theme; ignored")
    shared = shared.assign(secondary_theme=shared["secondary_theme"].mask(same, ""))
    for row in shared.to_dict("records"):
        try:
            Label.model_validate({k: row.get(k, "") for k in Label.model_fields})
        except ValueError as e:
            raise ValueError(
                f"{row['annotator']} {row['passage_id']}: incomplete or invalid label\n{e}"
            ) from e
    return shared.sort_values(["passage_id", "annotator"]).reset_index(drop=True)


def _majority(values: list[str]) -> str:
    """'pro (2-1)' style summary of the votes, or 'no majority'."""
    counts = Counter(values).most_common()
    if counts[0][1] * 2 <= len(values):
        return "no majority"
    return f"{counts[0][0]} ({'-'.join(str(c) for _, c in counts)})"


def _agreed_secondary(group: pd.DataFrame, theme: str) -> str:
    """A secondary theme counts only if a majority picked the same one (and it isn't the theme)."""
    picks = Counter(v for v in group["secondary_theme"] if v and v != theme)
    if picks:
        value, count = picks.most_common(1)[0]
        if count * 2 > len(group):
            return value
    return ""


def disputes(shared: pd.DataFrame) -> pd.DataFrame:
    """One row per disputed passage, with every annotator's votes side by side."""
    names = sorted(shared["annotator"].unique())
    rows = []
    for pid, g in shared.groupby("passage_id", sort=True):
        g = g.set_index("annotator").loc[names]
        disputed = [f for f in FIELDS if g[f].nunique() > 1]
        if not disputed:
            continue
        row = {"passage_id": pid, "text": g["text"].iloc[0], "disputed": ", ".join(disputed)}
        for f in FIELDS:
            row[f"{f}_votes"] = "  |  ".join(f"{a}: {g.at[a, f]}" for a in names)
            row[f"{f}_majority"] = _majority(list(g[f]))
            row[f"agreed_{f}"] = "" if f in disputed else g[f].iloc[0]
        row["confidence_votes"] = "  |  ".join(f"{a}: {g.at[a, 'confidence']}" for a in names)
        row["secondary_votes"] = "  |  ".join(f"{a}: {g.at[a, 'secondary_theme'] or '-'}" for a in names)
        row["annotator_notes"] = "\n".join(f"{a}: {g.at[a, 'notes']}" for a in names if g.at[a, "notes"])
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- the meeting form

SHEET_COLUMNS = [  # (header, width, editable)
    ("passage_id", 22, False),
    ("text", 80, False),
    ("disputed", 13, False),
    ("stance_votes", 30, False),
    ("stance_majority", 14, False),
    ("theme_votes", 40, False),
    ("theme_majority", 18, False),
    ("secondary_votes", 30, False),
    ("confidence_votes", 18, False),
    ("annotator_notes", 40, False),
    ("final_stance", 13, True),
    ("final_theme", 20, True),
    ("final_secondary_theme", 20, True),
    ("confidence", 12, True),
    ("rationale", 45, True),
    ("codebook_change", 35, True),
]


def write_adjudication_sheet(table: pd.DataFrame, path: Path, recall_ids: set[str] = frozenset()) -> None:
    """Write the adjudication sheet: one row per disputed passage, with input cells for the group's decision."""
    wb = Workbook()
    ws = wb.active
    ws.title = SHEET
    headers = [h for h, _, _ in SHEET_COLUMNS] + ["recall_check"]
    ws.append(headers)
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = HEADER_FILL

    for r in table.to_dict("records"):
        values = {
            **r,
            "final_stance": r["agreed_stance"],
            "final_theme": r["agreed_theme"],
            "recall_check": "yes" if r["passage_id"] in recall_ids else "",
        }
        ws.append([values.get(h, "") for h in headers])

    n = len(table) + 1
    for i, (name, width, editable) in enumerate(SHEET_COLUMNS, start=1):
        letter = ws.cell(row=1, column=i).column_letter
        ws.column_dimensions[letter].width = width
        for row in range(2, n + 1):
            c = ws.cell(row=row, column=i)
            agreed = name in ("final_stance", "final_theme") and c.value
            c.fill = AGREED_FILL if agreed else INPUT_FILL if editable else READONLY_FILL
            c.alignment = Alignment(vertical="top", wrap_text=True)
    for row in range(2, n + 1):
        ws.row_dimensions[row].height = _row_height(ws.cell(row=row, column=2).value or "", 80)

    col = {h: ws.cell(row=1, column=i).column_letter for i, h in enumerate(headers, start=1)}
    stances, themes = [s.value for s in Stance], [t.value for t in Theme]
    for name, dv in [
        ("final_stance", _dropdown(stances, False, "The group's decision. Green = everyone already agreed.")),
        ("final_theme", _dropdown(themes, False, "The group's decision. Green = everyone already agreed.")),
        ("final_secondary_theme", _dropdown(themes, True, "Optional. Must differ from final_theme.")),
        (
            "confidence",
            _dropdown(["3", "2", "1"], False, "How sure the group is: 3 clear, 2 probable, 1 guess"),
        ),
    ]:
        ws.add_data_validation(dv)
        dv.add(f"{col[name]}2:{col[name]}{n}")
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = f"A1:{col['recall_check']}{n}"
    _add_codebook_tab(wb)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def read_decisions(path: Path) -> pd.DataFrame:
    """Read the group's decisions from the adjudication sheet, as strings, indexed by passage_id."""
    df = pd.read_excel(path, sheet_name=SHEET, dtype=object).fillna("")
    df = df.map(lambda v: str(int(v)) if isinstance(v, float) and v.is_integer() else str(v).strip())
    return df.set_index("passage_id")


def sheet_has_decisions(path: Path) -> bool:
    """True if anyone has typed a decision the script didn't pre-fill."""
    if not Path(path).exists():
        return False
    ws = load_workbook(path, read_only=True)[SHEET]
    rows = ws.iter_rows(values_only=True)
    header = list(next(rows))
    typed = [header.index(c) for c in ("final_secondary_theme", "confidence", "rationale", "codebook_change")]
    return any(any(r[i] not in (None, "") for i in typed) for r in rows)


# ---------------------------------------------------------------- gold labels


def build_gold(
    shared: pd.DataFrame, decisions: pd.DataFrame, recall_ids: set[str] = frozenset()
) -> tuple[pd.DataFrame, list[str]]:
    """Gold labels for every shared passage. Returns (gold, problems); gold is only
    meaningful when problems is empty. Unanimous passages keep the shared label and the
    lowest confidence anyone gave; disputed ones take the group's decision from the sheet."""
    problems, rows = [], []
    for pid, g in shared.groupby("passage_id", sort=True):
        votes = {f: list(g[f]) for f in FIELDS}
        if all(len(set(v)) == 1 for v in votes.values()):
            theme = votes["theme"][0]
            rows.append(
                {
                    "passage_id": pid,
                    "stance": votes["stance"][0],
                    "theme": theme,
                    "secondary_theme": _agreed_secondary(g, theme),
                    "confidence": str(min(int(c) for c in g["confidence"])),
                    "annotator": "consensus",
                    "notes": "",
                    "resolution": "unanimous",
                    "went_with_majority": "",
                }
            )
            continue
        if pid not in decisions.index:
            problems.append(f"{pid}: disputed but missing from the adjudication sheet (re-run `make`)")
            continue
        d = decisions.loc[pid]
        missing = [c for c in ("final_stance", "final_theme", "confidence", "rationale") if not d.get(c)]
        if missing:
            problems.append(f"{pid}: fill in {', '.join(missing)}")
            continue
        notes = d["rationale"] + (f" | codebook: {d['codebook_change']}" if d.get("codebook_change") else "")
        row = {
            "passage_id": pid,
            "stance": d["final_stance"],
            "theme": d["final_theme"],
            "secondary_theme": d.get("final_secondary_theme", ""),
            "confidence": d["confidence"],
            "notes": notes,
        }
        top = {f: Counter(votes[f]).most_common(1)[0] for f in FIELDS}
        has_majority = all(n * 2 > len(votes[f]) for f, (_, n) in top.items())
        majority_held = all(n * 2 <= len(votes[f]) or v == row[f] for f, (v, n) in top.items())
        row["went_with_majority"] = "yes" if majority_held else "no"
        # every field had a majority and the decision followed it -> settled by majority vote;
        # otherwise (a 1-1-1 split, or the group overruled the majority) -> settled by discussion
        if has_majority and majority_held:
            row["annotator"], row["resolution"] = "majority", "majority_vote"
        else:
            row["annotator"], row["resolution"] = "group", "discussed"
        try:
            Label.model_validate({k: row[k] for k in Label.model_fields})
        except ValueError as e:
            problems.append(f"{pid}: {e.errors()[0]['msg'] if hasattr(e, 'errors') else e}")
            continue
        rows.append(row)
    gold = pd.DataFrame(rows, columns=GOLD_COLUMNS[:-1])
    gold["recall_check"] = gold["passage_id"].isin(recall_ids).map({True: "yes", False: ""})
    return gold, problems
