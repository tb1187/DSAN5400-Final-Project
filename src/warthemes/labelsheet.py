"""Labeling sheets as .xlsx "forms": dropdowns for stance/theme/confidence, wrapped passage
text, and a codebook quick-reference tab. Opens in Excel, Google Sheets (File > Import),
and LibreOffice with the dropdowns intact.

Column NAMES match the Label schema, so io.read_labels() reads these sheets directly.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from .codebook import load_codebook
from .schema import Stance, Theme

# Order shown to annotators: read the text, then fill in left to right.
COLUMNS = ["passage_id", "text", "stance", "theme", "secondary_theme", "confidence", "notes", "annotator"]
WIDTHS = {
    "passage_id": 22,
    "text": 95,
    "stance": 12,
    "theme": 22,
    "secondary_theme": 22,
    "confidence": 12,
    "notes": 30,
    "annotator": 11,
}
INPUT_COLUMNS = ["stance", "theme", "secondary_theme", "confidence", "notes"]

HEADER_FILL = PatternFill("solid", fgColor="1F3864")
INPUT_FILL = PatternFill("solid", fgColor="FFF8DC")  # light yellow: fill these in
READONLY_FILL = PatternFill("solid", fgColor="F2F2F2")  # grey: don't edit


def _row_height(text: str, width_chars: int) -> float:
    """Rough height so wrapped passages are readable without resizing (Excel doesn't
    auto-fit rows that openpyxl writes). ~15 points per line; capped to stay scrollable."""
    lines = sum(max(1, -(-len(para) // int(width_chars * 1.1))) for para in text.split("\n"))
    return min(15 * lines + 6, 409)  # 409 = Excel's max row height


def _dropdown(values: list[str], allow_blank: bool, prompt: str) -> DataValidation:
    """Make an Excel dropdown that accepts only `values` and shows `prompt` as help."""
    dv = DataValidation(type="list", formula1='"' + ",".join(values) + '"', allow_blank=allow_blank)
    dv.error, dv.errorTitle = "Pick a value from the list.", "Invalid value"
    dv.prompt, dv.promptTitle = prompt, "Codebook"
    dv.showErrorMessage = dv.showInputMessage = True
    return dv


def write_label_sheet(rows: pd.DataFrame, path: Path, annotator: str) -> None:
    """Write one annotator's sheet. `rows` needs passage_id and text columns."""
    wb = Workbook()
    ws = wb.active
    ws.title = "labels"

    ws.append(COLUMNS)
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(vertical="center")

    for r in rows.itertuples():
        ws.append([r.passage_id, r.text, "", "", "", "", "", annotator])

    n = len(rows) + 1
    for i, name in enumerate(COLUMNS, start=1):
        letter = ws.cell(row=1, column=i).column_letter
        ws.column_dimensions[letter].width = WIDTHS[name]
        fill = INPUT_FILL if name in INPUT_COLUMNS else READONLY_FILL
        for row in range(2, n + 1):
            c = ws.cell(row=row, column=i)
            c.fill = fill
            c.alignment = Alignment(vertical="top", wrap_text=(name in ("text", "notes")))
    for row in range(2, n + 1):
        ws.row_dimensions[row].height = _row_height(ws.cell(row=row, column=2).value or "", WIDTHS["text"])

    stances = [s.value for s in Stance]
    themes = [t.value for t in Theme]
    col = {name: ws.cell(row=1, column=i).column_letter for i, name in enumerate(COLUMNS, start=1)}
    for name, dv in [
        ("stance", _dropdown(stances, False, "Position on the war discussed. Decide this first.")),
        ("theme", _dropdown(themes, False, "Main idea the passage uses. See the 'codebook' tab.")),
        ("secondary_theme", _dropdown(themes, True, "Optional. Must differ from theme.")),
        ("confidence", _dropdown(["3", "2", "1"], False, "3 = clear, 2 = probable, 1 = guess")),
    ]:
        ws.add_data_validation(dv)
        dv.add(f"{col[name]}2:{col[name]}{n}")

    ws.freeze_panes = "C2"  # keep header and passage_id/text visible
    ws.auto_filter.ref = f"A1:{col['annotator']}{n}"

    _add_codebook_tab(wb)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def _add_codebook_tab(wb: Workbook) -> None:
    """Add a 'codebook' sheet with the stance and theme definitions for quick reference."""
    cb = load_codebook()
    ws = wb.create_sheet("codebook")
    ws.column_dimensions["A"].width = 24
    ws.column_dimensions["B"].width = 100
    bold = Font(bold=True)

    def section(title: str) -> None:
        """Append a blank row and a bold section title."""
        ws.append([])
        ws.append([title])
        ws.cell(row=ws.max_row, column=1).font = Font(bold=True, size=13)

    ws.append([f"Codebook v{cb['version']} quick reference. config/codebook.yaml is the authority."])
    ws.cell(row=1, column=1).font = Font(italic=True)

    section("STANCE: position on the war discussed (decide first)")
    for key, e in cb["stances"].items():
        ws.append([key, " ".join(e["definition"].split())])
    section("THEME: the main idea the passage uses")
    for key, e in cb["themes"].items():
        ws.append([key, " ".join(e["definition"].split())])
    section("RULES")
    for rule in cb["stance_rules"] + cb["annotation_rules"]:
        ws.append(["", " ".join(str(rule).split())])

    for row in ws.iter_rows(min_row=2):
        if row[0].value:
            row[0].font = bold
        for c in row:
            c.alignment = Alignment(vertical="top", wrap_text=True)
