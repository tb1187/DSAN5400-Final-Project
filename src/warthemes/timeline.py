"""Stance and theme prevalence over time: the project's main finding.

Primary analysis: speeches only (the one genre covering every conflict). Other genres are a
secondary comparison, plotted separately per genre, never pooled with speeches, so a change
in genre mix can't masquerade as a change over time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import CONFLICT_ORDER


def share_by_conflict(df: pd.DataFrame, col: str = "stance") -> pd.DataFrame:
    """Share of passages in each category of `col` per conflict (rows sum to 1),
    rows in chronological order. `col` can be gold labels or classifier predictions."""
    share = pd.crosstab(df["conflict"], df[col], normalize="index")
    return share.reindex([c for c in CONFLICT_ORDER if c in share.index])


def bootstrap_share_ci(
    df: pd.DataFrame, col: str, value: str, n_boot: int = 2000, seed: int = 42
) -> pd.DataFrame:
    """Share of `col == value` per conflict with 95% CIs.

    Resamples DOCUMENTS (not passages) within each conflict, since passages from one speech
    aren't independent. Returns columns: conflict, share, lo, hi, n_docs, n_passages.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for conflict in [c for c in CONFLICT_ORDER if c in set(df["conflict"])]:
        sub = df[df["conflict"] == conflict]
        per_doc = sub.groupby("doc_id")[col].agg(lambda s: ((s == value).sum(), len(s)))
        hits = np.array([h for h, _ in per_doc])
        totals = np.array([n for _, n in per_doc])
        idx = rng.integers(0, len(per_doc), size=(n_boot, len(per_doc)))
        boots = hits[idx].sum(axis=1) / totals[idx].sum(axis=1)
        rows.append({
            "conflict": conflict,
            "share": hits.sum() / totals.sum(),
            "lo": float(np.percentile(boots, 2.5)),
            "hi": float(np.percentile(boots, 97.5)),
            "n_docs": len(per_doc),
            "n_passages": int(totals.sum()),
        })
    return pd.DataFrame(rows)


def plot_share(share: pd.DataFrame, path) -> None:
    """TODO(owner): stacked bar chart of share_by_conflict output, conflicts on the x-axis in
    the given (chronological) order; annotate n_docs per bar so thin conflicts are visible."""
    raise NotImplementedError


# ---------------------------------------------------------------- stance timeline

CONFLICT_NAMES = {
    "civil_war": "Civil War", "spanish_american": "Spanish-\nAmerican", "wwi": "WWI", "wwii": "WWII",
    "korea": "Korea", "vietnam": "Vietnam", "gulf_war": "Gulf War", "iraq_afghanistan": "Iraq/\nAfghanistan",
}
# diverging pair (pro / anti) with a neutral gray between them; see the dataviz reference palette
STANCE_STYLE = {"pro": ("#257de0", "Pro"), "neutral": ("#8a8a8a", "Neutral"), "anti": ("#ec4647", "Anti")}
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def stance_timeline_table(df: pd.DataFrame, stances=("pro", "neutral", "anti"), n_boot: int = 2000,
                          seed: int = 42) -> pd.DataFrame:
    """Long table: conflict, stance, share, lo, hi, n_docs, n_passages, years."""
    parts = [bootstrap_share_ci(df, "stance", s, n_boot=n_boot, seed=seed).assign(stance=s) for s in stances]
    out = pd.concat(parts, ignore_index=True)
    years = df.groupby("conflict")["year"].agg(["min", "max"])
    out["years"] = out["conflict"].map(
        lambda c: f"{years.at[c, 'min']}" if years.at[c, "min"] == years.at[c, "max"]
        else f"{years.at[c, 'min']}\u2013{str(years.at[c, 'max'])[-2:]}")
    return out


def plot_stance_timeline(table: pd.DataFrame, path, title: str, subtitle: str) -> None:
    """Share of passages per stance across conflicts, with 95% CIs (whole speeches
    resampled). Conflicts are ordered categories, evenly spaced, not a time scale."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conflicts = [c for c in CONFLICT_ORDER if c in set(table["conflict"])]
    x = np.arange(len(conflicts))
    fig, ax = plt.subplots(figsize=(11, 6), dpi=200)
    fig.patch.set_facecolor("white")
    ends = []
    for stance, (color, label) in STANCE_STYLE.items():
        t = table[table["stance"] == stance].set_index("conflict").loc[conflicts]
        ax.fill_between(x, t["lo"] * 100, t["hi"] * 100, color=color, alpha=0.14, linewidth=0)
        ax.plot(x, t["share"] * 100, color=color, linewidth=2, label=label, zorder=3)
        ax.scatter(x, t["share"] * 100, s=42, color=color, edgecolor="white", linewidth=1.5, zorder=4)
        ends.append([t["share"].iloc[-1] * 100, f"{label} {t['share'].iloc[-1]:.0%}"])
    # direct labels at the right end, pushed apart so they never overlap (min 5 points)
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 5)
    for y, text in ends:
        ax.annotate(text, (x[-1], y), xytext=(12, 0), textcoords="offset points", va="center",
                    fontsize=10, color=INK, annotation_clip=False)

    meta = table.drop_duplicates("conflict").set_index("conflict").loc[conflicts]
    ax.set_xticks(x, [f"{CONFLICT_NAMES[c]}\n{meta.at[c, 'years']}" for c in conflicts], fontsize=9.5, color=INK)
    for i, c in enumerate(conflicts):  # sample size under each conflict, so thin cells are visible
        ax.annotate(f"{meta.at[c, 'n_docs']} speeches\n{meta.at[c, 'n_passages']} passages",
                    (i, 0), xytext=(0, -62), textcoords="offset points", ha="center", va="top",
                    fontsize=7.5, color=INK_2, annotation_clip=False, linespacing=1.3)
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.4, len(conflicts) - 0.4)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter())
    ax.set_ylabel("Share of passages", color=INK_2, fontsize=10)
    ax.tick_params(colors=INK_2, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.legend(loc="upper left", frameon=False, ncol=3, fontsize=10, labelcolor=INK,
              bbox_to_anchor=(0, 1.0))
    fig.text(0.06, 0.955, title, fontsize=15, fontweight="bold", color=INK, ha="left")
    fig.text(0.06, 0.915, subtitle, fontsize=10, color=INK_2, ha="left")
    fig.text(0.06, 0.02, "Years are the dates of the speeches in the corpus, not the dates of the war.",
             fontsize=8, color=INK_2, ha="left")
    fig.subplots_adjust(left=0.06, right=0.88, top=0.86, bottom=0.24)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- theme timeline (small multiples)

THEME_ORDER = ["justification", "unity_resolve", "glory_patriotism", "sacrifice_duty",
               "peace_reconciliation", "neutral_report", "anti_war_futility", "trauma_aftermath"]
THEME_NAMES = {
    "justification": "Justification", "unity_resolve": "Unity & resolve",
    "glory_patriotism": "Glory & patriotism", "sacrifice_duty": "Sacrifice & duty",
    "peace_reconciliation": "Peace & reconciliation", "neutral_report": "Neutral report",
    "anti_war_futility": "Anti-war / futility", "trauma_aftermath": "Trauma & aftermath",
}
CONFLICT_SHORT = {"civil_war": "CW", "spanish_american": "SA", "wwi": "WWI", "wwii": "WWII",
                  "korea": "KOR", "vietnam": "VN", "gulf_war": "GULF", "iraq_afghanistan": "IRQ/AFG"}


def theme_timeline_table(df: pd.DataFrame, themes=THEME_ORDER, n_boot: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Long table: conflict, theme, share, lo, hi, n_docs, n_passages."""
    parts = [bootstrap_share_ci(df, "theme", t, n_boot=n_boot, seed=seed).assign(theme=t) for t in themes]
    return pd.concat(parts, ignore_index=True)


def plot_theme_small_multiples(table: pd.DataFrame, path, title: str, subtitle: str, footnote: str = "") -> None:
    """One panel per theme (2 x 4), same y-scale everywhere so panels compare directly.
    Each panel: share of passages with that theme per conflict, 95% CI band, peak labeled."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    color = STANCE_STYLE["pro"][0]  # one series per panel: the panel title carries identity
    themes = [t for t in THEME_ORDER if t in set(table["theme"])]
    conflicts = [c for c in CONFLICT_ORDER if c in set(table["conflict"])]
    x = np.arange(len(conflicts))
    ymax = min(100, np.ceil(table["hi"].max() * 10) * 10 + 5)
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2), dpi=200, sharex=True, sharey=True)
    fig.patch.set_facecolor("white")
    for ax, theme in zip(axes.flat, themes):
        t = table[table["theme"] == theme].set_index("conflict").loc[conflicts]
        ax.fill_between(x, t["lo"] * 100, t["hi"] * 100, color=color, alpha=0.14, linewidth=0)
        ax.plot(x, t["share"] * 100, color=color, linewidth=2, zorder=3)
        ax.scatter(x, t["share"] * 100, s=22, color=color, edgecolor="white", linewidth=1.2, zorder=4)
        peak = int(np.argmax(t["share"].to_numpy()))
        ax.annotate(f"{t['share'].iloc[peak]:.0%}", (peak, t["share"].iloc[peak] * 100), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=8.5, color=INK)
        ax.set_title(THEME_NAMES[theme], loc="left", fontsize=11, color=INK, fontweight="bold")
        ax.set_ylim(0, ymax)
        ax.set_xlim(-0.5, len(conflicts) - 0.5)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
        ax.tick_params(colors=INK_2, length=0, labelsize=8)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
    for ax in axes[-1]:
        ax.set_xticks(x, [CONFLICT_SHORT[c] for c in conflicts], rotation=45, ha="right", rotation_mode="anchor")
    for ax in axes.flat[len(themes):]:
        ax.set_visible(False)
    fig.text(0.04, 0.965, title, fontsize=15, fontweight="bold", color=INK, ha="left")
    fig.text(0.04, 0.93, subtitle, fontsize=10, color=INK_2, ha="left")
    if footnote:
        fig.text(0.04, 0.02, footnote, fontsize=8, color=INK_2, ha="left")
    fig.subplots_adjust(left=0.05, right=0.98, top=0.85, bottom=0.14, hspace=0.35, wspace=0.12)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
