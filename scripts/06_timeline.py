"""Stance over time: share of passages pro / neutral / anti per conflict, from the LLM
classifier's labels (data/llm_labels/corpus_labels.csv), presidential speeches only.

Two versions:
  stance_all_passages   every passage, including ones not about war (theme "other")
  stance_war_related    passages about war only (theme != "other"); closer to the question,
                        because 19th-century annual messages are mostly about other business

    python scripts/06_timeline.py

plus theme_war_related: share of each theme among war-related passages, one small panel
per theme on a shared scale.

Writes PNGs and the plotted numbers (CSV, the table view) to results/figures/.
95% CIs resample whole speeches within each conflict.
"""

import pandas as pd

from warthemes import DATA_DIR, RESULTS_DIR
from warthemes.timeline import (CONFLICT_SHORT, THEME_ORDER, plot_stance_timeline, plot_theme_small_multiples,
                                 stance_timeline_table, theme_timeline_table)

LABELS = DATA_DIR / "llm_labels" / "corpus_labels.csv"
OUT = RESULTS_DIR / "figures"


def main() -> None:
    df = pd.read_csv(LABELS, keep_default_na=False)
    OUT.mkdir(parents=True, exist_ok=True)
    n_mixed = int((df["stance"] == "mixed").sum())
    note = f"{n_mixed} passages labeled mixed are counted but not drawn." if n_mixed else ""
    versions = {
        "stance_all_passages": (df, "How presidents talk about the wars they lead: stance by conflict",
                                f"All {len(df):,} speech passages. Shaded bands: 95% CI, resampling whole speeches. {note}"),
        "stance_war_related": (df[df["theme"] != "other"],
                               "Stance by conflict, passages about war only",
                               f"{int((df['theme'] != 'other').sum()):,} passages (theme ≠ other). "
                               f"Shaded bands: 95% CI, resampling whole speeches. {note}"),
    }
    for name, (sub, title, subtitle) in versions.items():
        table = stance_timeline_table(sub)
        table.to_csv(OUT / f"{name}.csv", index=False)
        plot_stance_timeline(table, OUT / f"{name}.png", title, subtitle.strip())
        wide = table.pivot(index="conflict", columns="stance", values="share").loc[table["conflict"].unique()]
        print(f"\n{name}  ({len(sub)} passages)\n{(wide * 100).round(0).to_string()}")
        print(f"[ok] {OUT / (name + '.png')}")

    war = df[df["theme"] != "other"]
    table = theme_timeline_table(war)
    table.to_csv(OUT / "theme_war_related.csv", index=False)
    years = war.groupby("conflict")["year"].agg(["min", "max"])
    key = " \u00b7 ".join(f"{CONFLICT_SHORT[c]} {years.at[c, 'min']}\u2013{str(years.at[c, 'max'])[-2:]}"
                          for c in table["conflict"].unique())
    plot_theme_small_multiples(
        table, OUT / "theme_war_related.png",
        "What presidents say about war: theme by conflict",
        f"Share of the {len(war):,} war-related speech passages with each main theme. "
        "Shaded bands: 95% CI, resampling whole speeches. Same scale in every panel.",
        footnote=f"{key}  (years of the speeches in the corpus)")
    wide = table.pivot(index="conflict", columns="theme", values="share").loc[table["conflict"].unique(), THEME_ORDER]
    print(f"\ntheme_war_related  ({len(war)} passages)\n{(wide * 100).round(0).to_string()}")
    print(f"[ok] {OUT / 'theme_war_related.png'}")


if __name__ == "__main__":
    main()
