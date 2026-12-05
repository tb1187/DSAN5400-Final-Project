import pandas as pd
from openpyxl import load_workbook

from warthemes.io import read_labels
from warthemes.labelsheet import COLUMNS, write_label_sheet

ROWS = pd.DataFrame(
    {
        "passage_id": ["presidency_1::000", "presidency_1::001", "presidency_2::000"],
        "text": ["We will not tire.", "Line one.\n\nLine two.", "Tariffs on wool."],
    }
)


def test_sheet_has_dropdowns_and_codebook_tab(tmp_path):
    """Sheet has dropdowns and codebook tab."""
    path = tmp_path / "annotator_tb.xlsx"
    write_label_sheet(ROWS, path, annotator="tb")
    wb = load_workbook(path)
    assert wb.sheetnames == ["labels", "codebook"]
    ws = wb["labels"]
    assert [c.value for c in ws[1]] == COLUMNS
    lists = {str(dv.sqref): dv.formula1 for dv in ws.data_validations.dataValidation}
    col = {name: ws.cell(row=1, column=i).column_letter for i, name in enumerate(COLUMNS, start=1)}
    assert lists[f"{col['stance']}2:{col['stance']}4"] == '"pro,anti,neutral,mixed"'
    assert "justification" in lists[f"{col['theme']}2:{col['theme']}4"]
    assert lists[f"{col['confidence']}2:{col['confidence']}4"] == '"3,2,1"'


def test_filled_sheet_reads_back_as_labels(tmp_path):
    """Filled sheet reads back as labels."""
    path = tmp_path / "annotator_tb.xlsx"
    write_label_sheet(ROWS, path, annotator="tb")
    wb = load_workbook(path)
    ws = wb["labels"]
    col = {name: i for i, name in enumerate(COLUMNS, start=1)}
    ws.cell(row=2, column=col["stance"], value="pro")
    ws.cell(row=2, column=col["theme"], value="unity_resolve")
    ws.cell(row=2, column=col["confidence"], value=3)  # number, as a spreadsheet app may store it
    ws.cell(row=4, column=col["stance"], value="neutral")
    ws.cell(row=4, column=col["theme"], value="other")
    ws.cell(row=4, column=col["confidence"], value=2.0)
    ws.cell(row=4, column=col["notes"], value="tariffs")
    wb.save(path)

    labels = read_labels(path)  # row 3 is blank and skipped
    assert list(labels["passage_id"]) == ["presidency_1::000", "presidency_2::000"]
    assert list(labels["confidence"]) == [3, 2]
    assert list(labels["annotator"]) == ["tb", "tb"]
