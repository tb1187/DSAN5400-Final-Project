"""Score label sources (Claude, the baseline, a majority-class reference) against the
group's majority-vote labels in gold.csv, and plot the comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .classify import bootstrap_ci, score
from .timeline import AXIS, GRID, INK, INK_2, STANCE_STYLE

METRICS = {"accuracy": "Accuracy", "macro_f1": "Macro-F1"}


def score_table(
    gold: pd.DataFrame,
    predictions: dict[str, pd.DataFrame],
    targets=("stance", "theme"),
    n_boot: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """Long table: target, source, metric, value, lo, hi, n.

    gold: passage_id, doc_id and one column per target. predictions: source name ->
    passage_id and one column per target. Every source is scored on the same passages; the
    majority-class reference ("always the most common label") is added per target.
    Macro-F1 averages over the classes that appear in gold."""
    rows = []
    for t in targets:
        labels = sorted(set(gold[t]))
        majority = gold[t].value_counts().idxmax()
        sources = {
            name: gold[["passage_id"]]
            .merge(p[["passage_id", t]], on="passage_id", how="left", validate="one_to_one")[t]
            .to_numpy()
            for name, p in predictions.items()
        }
        sources[f"Always '{majority}'"] = np.full(len(gold), majority)
        for name, pred in sources.items():
            if pd.isna(pred).any():
                raise ValueError(f"{name} has no {t} label for {int(pd.isna(pred).sum())} gold passages")
            m = score(gold[t], pred, labels=labels)
            for metric in METRICS:
                lo, hi = bootstrap_ci(
                    gold[t], pred, gold["doc_id"], metric, n_boot=n_boot, seed=seed, labels=labels
                )
                rows.append(
                    {
                        "target": t,
                        "source": name,
                        "metric": metric,
                        "value": m[metric],
                        "lo": lo,
                        "hi": hi,
                        "n": m["n"],
                    }
                )
    return pd.DataFrame(rows)


def plot_scores(table: pd.DataFrame, path, title: str, subtitle: str) -> None:
    """Rows = targets, columns = metrics; in each panel one dot per source with its 95% CI."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    color = STANCE_STYLE["pro"][0]
    targets = list(dict.fromkeys(table["target"]))
    metrics = [m for m in METRICS if m in set(table["metric"])]
    fig, axes = plt.subplots(
        len(targets),
        len(metrics),
        figsize=(11, 2.1 + 1.7 * len(targets)),
        dpi=200,
        sharex=True,
        squeeze=False,
    )
    fig.patch.set_facecolor("white")
    for r, t in enumerate(targets):
        for c, metric in enumerate(metrics):
            ax = axes[r][c]
            d = table[(table["target"] == t) & (table["metric"] == metric)].reset_index(drop=True)
            y = np.arange(len(d))[::-1]
            ax.hlines(y, d["lo"], d["hi"], color=color, alpha=0.35, linewidth=4, capstyle="round")
            ax.scatter(d["value"], y, s=70, color=color, edgecolor="white", linewidth=1.5, zorder=3)
            for yi, v, hi in zip(y, d["value"], d["hi"]):
                ax.annotate(
                    f"{v:.2f}",
                    (hi, yi),
                    xytext=(8, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=9.5,
                    color=INK,
                )
            ax.set_yticks(y, d["source"] if c == 0 else [""] * len(d), fontsize=10, color=INK)
            ax.set_ylim(-0.6, len(d) - 0.4)
            ax.set_xlim(0, 1.08)
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
            ax.tick_params(colors=INK_2, length=0, labelsize=9)
            ax.grid(axis="x", color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color(AXIS)
            ax.set_title(
                f"{t.capitalize()} · {METRICS[metric].lower() if metric == 'accuracy' else METRICS[metric]}",
                loc="left",
                fontsize=11,
                color=INK,
                fontweight="bold",
            )
    fig.text(0.02, 0.955, title, fontsize=15, fontweight="bold", color=INK, ha="left")
    fig.text(0.02, 0.905, subtitle, fontsize=10, color=INK_2, ha="left")
    fig.subplots_adjust(left=0.14, right=0.97, top=0.8, bottom=0.08, hspace=0.5, wspace=0.12)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
