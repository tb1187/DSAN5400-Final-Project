"""Check a labeling sheet before handing it in.

    python scripts/check_labels.py data/labels/annotator_tb.xlsx

Reports progress, any invalid rows (with line numbers), and the label distribution.
Run it as often as you like; it never modifies the file.
"""

import sys

import pandas as pd
from pydantic import ValidationError

from warthemes.io import read_label_table
from warthemes.schema import Label


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    path = sys.argv[1]
    df = read_label_table(path)

    errors, done = [], []
    for line, row in enumerate(df.to_dict("records"), start=2):
        if not row.get("stance") and not row.get("theme"):
            continue
        fields = {k: v.strip() for k, v in row.items() if k in Label.model_fields}
        try:
            done.append(Label.model_validate(fields))
        except ValidationError as e:
            msgs = "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())
            errors.append(f"  line {line} ({row.get('passage_id')}): {msgs}")

    print(f"{path}: {len(done)} of {len(df)} labeled, {len(errors)} with errors")
    if errors:
        print("Fix these rows:")
        print("\n".join(errors))
    if done:
        labels = pd.DataFrame([l.model_dump() for l in done])
        print("\nstance:", labels["stance"].value_counts().to_dict())
        print("theme: ", labels["theme"].value_counts().to_dict())
    if len(done) == len(df) and not errors:
        print("\nAll done. Hand it in (see data/labels/INSTRUCTIONS.md).")


if __name__ == "__main__":
    main()
