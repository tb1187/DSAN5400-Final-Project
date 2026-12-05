"""Check a labeling sheet before handing it in.

    python scripts/check_labels.py data/labels/annotator_tb.xlsx

Reports progress, any invalid rows (with line numbers), and the label distribution.
Run it as often as you like; it never modifies the file.
"""

import logging
import sys

import pandas as pd
from pydantic import ValidationError

from warthemes.io import read_label_table
from warthemes.log import setup_logging
from warthemes.schema import Label

logger = logging.getLogger("check_labels")


def main() -> None:
    """Check one labeling sheet and log its progress, errors and label counts."""
    setup_logging()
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

    logger.info(f"{path}: {len(done)} of {len(df)} labeled, {len(errors)} with errors")
    if errors:
        logger.warning("Fix these rows:\n%s", "\n".join(errors))
    if done:
        labels = pd.DataFrame([l.model_dump() for l in done])
        logger.info(f"stance: {labels['stance'].value_counts().to_dict()}")
        logger.info(f"theme:  {labels['theme'].value_counts().to_dict()}")
    if len(done) == len(df) and not errors:
        logger.info("All done. Hand it in (see data/labels/INSTRUCTIONS.md).")


if __name__ == "__main__":
    main()
