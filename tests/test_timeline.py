import pandas as pd

from warthemes.timeline import bootstrap_share_ci, share_by_conflict


def make_df():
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


def test_share_by_conflict_is_chronological_and_normalized():
    share = share_by_conflict(make_df(), "stance")
    assert list(share.index) == ["wwi", "vietnam"]
    assert (share.sum(axis=1).round(9) == 1).all()
    assert share.loc["vietnam", "anti"] == 0.75


def test_bootstrap_ci_brackets_point_estimate():
    ci = bootstrap_share_ci(make_df(), "stance", "pro", n_boot=500)
    assert list(ci["conflict"]) == ["wwi", "vietnam"]
    assert ((ci["lo"] <= ci["share"]) & (ci["share"] <= ci["hi"])).all()
    assert list(ci["n_docs"]) == [2, 2]
