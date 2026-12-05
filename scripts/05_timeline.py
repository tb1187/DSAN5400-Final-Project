"""Stance over time: share of passages pro / neutral / anti per conflict, from the LLM
classifier's labels (data/llm_labels/corpus_labels.csv), presidential speeches only.

Two versions:
  stance_all_passages   every passage, including ones not about war (theme "other")
  stance_war_related    passages about war only (theme != "other"); closer to the question,
                        because 19th-century annual messages are mostly about other business

    python scripts/05_timeline.py

plus theme_war_related: share of each theme among war-related passages, one small panel
per theme on a shared scale.

Writes PNGs and the plotted numbers (CSV, the table view) to results/figures/.
95% CIs resample whole speeches within each conflict.
"""

import logging

import pandas as pd

from warthemes import DATA_DIR, RESULTS_DIR
from warthemes.log import setup_logging
from warthemes.timeline import (
    THEME_ORDER,
    plot_stance_timeline,
    plot_theme_small_multiples,
    stance_timeline_table,
    theme_timeline_table,
)

logger = logging.getLogger("05_timeline")

LABELS = DATA_DIR / "llm_labels" / "corpus_labels.csv"
OUT = RESULTS_DIR / "figures"


def main() -> None:
    """Make the stance and theme by conflict charts and tables."""
    setup_logging()
    df = pd.read_csv(LABELS, keep_default_na=False)
    OUT.mkdir(parents=True, exist_ok=True)
    versions = {
        "stance_all_passages": (df, "Stance by conflict", "All speech passages · bands: 95% CI"),
        "stance_war_related": (
            df[df["theme"] != "other"],
            "Stance by conflict",
            "Passages about war · bands: 95% CI",
        ),
    }
    for name, (sub, title, subtitle) in versions.items():
        table = stance_timeline_table(sub)
        table.to_csv(OUT / f"{name}.csv", index=False)
        plot_stance_timeline(table, OUT / f"{name}.png", title, subtitle.strip())
        wide = table.pivot(index="conflict", columns="stance", values="share").loc[table["conflict"].unique()]
        logger.info(f"{name}  ({len(sub)} passages)\n{(wide * 100).round(0).to_string()}")
        logger.info(f"wrote {OUT / (name + '.png')}")

    war = df[df["theme"] != "other"]
    table = theme_timeline_table(war)
    table.to_csv(OUT / "theme_war_related.csv", index=False)
    plot_theme_small_multiples(
        table,
        OUT / "theme_war_related.png",
        "Theme by conflict",
        "Share of passages about war · bands: 95% CI",
    )
    wide = table.pivot(index="conflict", columns="theme", values="share").loc[
        table["conflict"].unique(), THEME_ORDER
    ]
    logger.info(f"theme_war_related  ({len(war)} passages)\n{(wide * 100).round(0).to_string()}")
    logger.info(f"wrote {OUT / 'theme_war_related.png'}")


if __name__ == "__main__":
    main()
