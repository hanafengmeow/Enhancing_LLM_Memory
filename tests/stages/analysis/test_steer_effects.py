"""E5's per-paper effects (elm.stages.analysis.steer_effects) on the toy run of test_steer_partial.py: the bootstrap
intervals of every effect, hand-checkable, and the ``<cell>:controls`` condition as the per-paper mean of the cell's
controls."""

import pytest

from elm.stages.analysis.results import ALL, SETTINGS, load_entry

from .test_steer_partial import _run, sid


def test_intervals_are_hand_checkable(tmp_dir):
    """Every paper's effect is the same in the toy (but p6 under pca at layer 1 and p1's NaN): a resample of the
    papers cannot move the mean, so the interval is [effect, effect]; with every effect 0 (layer 2, strength 1,
    mean and pca) it is [0, 0]; the baseline's is [0, 0]; pca at layer 1 over all papers (p6 one above the rest)
    has an interval around 0.5 + 1/6 that is not a point."""
    s = load_entry(_run(tmp_dir), "E5", SETTINGS).set_index(["group", "metric", "setting_id"])
    assert "run" in s.columns and {"ci_low", "ci_high"} <= set(s.columns)
    zero = s.loc[(ALL, "m", sid("real", "c1", "mean", 0, 2, 1))]
    assert (zero["effect"], zero["ci_low"], zero["ci_high"]) == (0.0, 0.0, 0.0)
    base = s.loc[("known", "m", "baseline")]
    assert (base["effect"], base["ci_low"], base["ci_high"]) == (0.0, 0.0, 0.0)
    shuffled = s.loc[("known", "m", sid("shuffled", "c1", "mean", 1, 0, 1))]
    assert shuffled["ci_low"] == pytest.approx(0.4) and shuffled["ci_high"] == pytest.approx(0.4)
    pca = s.loc[(ALL, "m", sid("real", "c1", "pca", 0, 1, 1))]
    assert pca["effect"] == pytest.approx(0.5 + 1 / 6) and 0.5 <= pca["ci_low"] < pca["effect"] < pca["ci_high"] <= 1.5
    c = load_entry(_run(tmp_dir / "cells"), "E5").set_index(["group", "metric", "setting_id"])
    assert c.loc[(ALL, "m", sid("real", "c1", "mean", 0, 2, 1)), ["ci_low", "ci_high"]].tolist() == [0.0, 0.0]


def test_the_controls_condition_is_the_per_paper_mean_of_the_cells_controls(tmp_dir):
    """At layer 1, strength 1 the controls' effects on m are 0.10, 0.20, 0.30 on every paper: the condition
    ``L1-a0.02-p1gen:controls`` has effect 0.20 with the interval [0.2, 0.2] on every group; on info the random
    direction s1 is NaN, so the mean is over the other two (0.02 and 0.03: 0.025); a cell that is not finished has
    no condition; the condition is no control of the cells table (the ranks are unchanged)."""
    out = _run(tmp_dir)
    s = load_entry(out, "E5", SETTINGS)
    cond = s[s["kind"] == "controls"]
    assert set(cond["setting_id"]) == {"L0-a0.01-p1gen:controls", "L0-a0.02-p1gen:controls", "L2-a0.03-p1gen:controls", "L1-a0.02-p1gen:controls"}
    assert set(cond["method"]) == {"none"} and cond["sign"].isna().all() and set(cond["strength"]) == {1, 2}
    r = cond.set_index(["group", "metric", "setting_id"])
    for g in (ALL, "known", "unknown"):
        row = r.loc[(g, "m", "L1-a0.02-p1gen:controls")]
        assert (row["effect"], row["ci_low"], row["ci_high"], row["layer"], row["alpha"]) == (pytest.approx(0.2),) * 3 + (1, pytest.approx(0.02))
    assert r.loc[(ALL, "m", "L1-a0.02-p1gen:controls"), "n"] == 6 and r.loc[("known", "m", "L1-a0.02-p1gen:controls"), "n"] == 3
    assert r.loc[(ALL, "info", "L1-a0.02-p1gen:controls"), "effect"] == pytest.approx(0.025)
    assert r.loc[(ALL, "m", "L1-a0.02-p1gen:controls"), "mean"] == pytest.approx(3.5 + 0.2)
    c = load_entry(out, "E5")
    assert (c["n_controls_in_cell"] <= 3).all() and "controls" not in set(c["setting_id"].str.split(":").str[-1])
    assert (c.loc[c["setting_id"] == sid("real", "c1", "mean", 0, 1, 1), "rank_in_cell"] == 1).all()




def test_the_interval_level_comes_from_the_config_and_is_recorded(tmp_dir, monkeypatch):
    """base.yaml analysis.ci_level sets the level of every E5 interval and run.json records it (review of 2026-10-27,
    AC-5: the level was a constant in the code): pca at layer 1 (p6 one above the rest) has a narrower 50% interval
    than its 95% one."""
    import json

    from elm.stages.analysis import pipeline

    wide = _run(tmp_dir / "wide")
    assert json.loads((wide / "run.json").read_text())["settings"]["ci_level"] == 0.95
    own = pipeline.analysis_settings
    monkeypatch.setattr(pipeline, "analysis_settings", lambda: {**own(), "ci_level": 0.5})
    narrow = _run(tmp_dir / "narrow")
    assert json.loads((narrow / "run.json").read_text())["settings"]["ci_level"] == 0.5
    key = (ALL, "m", sid("real", "c1", "pca", 0, 1, 1))
    w = load_entry(wide, "E5", SETTINGS).set_index(["group", "metric", "setting_id"]).loc[key]
    n = load_entry(narrow, "E5", SETTINGS).set_index(["group", "metric", "setting_id"]).loc[key]
    assert w["ci_low"] <= n["ci_low"] <= n["ci_high"] <= w["ci_high"] and (n["ci_high"] - n["ci_low"]) < (w["ci_high"] - w["ci_low"])
