import pandas as pd
import pytest

from warthemes.timeline import bootstrap_share_ci


def make_df():
    """Make labeled passages for two conflicts, listed out of chronological order."""
    rows = []
    # vietnam listed first on purpose: output must still be chronological
    for doc, conflict, stances in [
        ("presidency_a", "vietnam", ["anti", "anti", "pro"]),
        ("presidency_b", "vietnam", ["anti"]),
        ("presidency_c", "wwi", ["pro", "pro"]),
        ("presidency_d", "wwi", ["pro", "neutral"]),
    ]:
        rows += [{"doc_id": doc, "conflict": conflict, "stance": s} for s in stances]
    return pd.DataFrame(rows)


def test_bootstrap_ci_brackets_point_estimate():
    """Bootstrap ci brackets point estimate."""
    ci = bootstrap_share_ci(make_df(), "stance", "pro", n_boot=500)
    assert list(ci["conflict"]) == ["wwi", "vietnam"]
    assert ((ci["lo"] <= ci["share"]) & (ci["share"] <= ci["hi"])).all()
    assert list(ci["n_docs"]) == [2, 2]


def test_stance_timeline_table_has_every_stance_and_year_span():
    """Stance timeline table has every stance and year span."""
    from warthemes.timeline import stance_timeline_table

    df = make_df().assign(year=lambda d: d["conflict"].map({"wwi": 1917, "vietnam": 1965}))
    t = stance_timeline_table(df, n_boot=200)
    assert set(t["stance"]) == {"pro", "neutral", "anti"} and len(t) == 6
    assert t.set_index(["conflict", "stance"]).at[("vietnam", "anti"), "share"] == 0.75
    assert set(t["years"]) == {"1917", "1965"}


def test_theme_timeline_table_shares_sum_to_one_and_plot_renders(tmp_path):
    """Theme timeline table shares sum to one and plot renders."""
    from warthemes.timeline import (
        THEME_ORDER,
        plot_theme_small_multiples,
        theme_timeline_table,
    )

    themes = ["justification", "peace_reconciliation", "unity_resolve", "justification"]
    df = make_df().assign(theme=lambda d: [themes[i % 4] for i in range(len(d))])
    t = theme_timeline_table(df, n_boot=100)
    assert len(t) == 2 * len(THEME_ORDER)
    assert (t.groupby("conflict")["share"].sum().round(6) == 1).all()
    assert ((t["lo"] <= t["share"] + 1e-9) & (t["share"] <= t["hi"] + 1e-9)).all()
    plot_theme_small_multiples(t, tmp_path / "x.png", "t", "s", footnote="f")
    assert (tmp_path / "x.png").stat().st_size > 0


def test_score_table_scores_every_source_on_gold(tmp_path):
    """Score table scores every source on gold."""
    from warthemes.model_scores import plot_scores, score_table

    gold = pd.DataFrame(
        {
            "passage_id": [f"p{i}" for i in range(6)],
            "doc_id": ["a", "a", "b", "b", "c", "c"],
            "stance": ["pro", "pro", "pro", "neutral", "neutral", "anti"],
        }
    )
    perfect = gold[["passage_id", "stance"]]
    t = score_table(gold, {"Perfect": perfect}, targets=("stance",), n_boot=50)
    assert set(t["source"]) == {"Perfect", "Always 'pro'"}
    row = t.set_index(["source", "metric"])
    assert (
        row.at[("Perfect", "accuracy"), "value"] == 1.0
        and row.at[("Always 'pro'", "accuracy"), "value"] == 0.5
    )
    with pytest.raises(ValueError, match="no stance label"):
        score_table(gold, {"Partial": perfect.iloc[:3]}, targets=("stance",), n_boot=10)
    plot_scores(t, tmp_path / "s.png", "t", "s")
