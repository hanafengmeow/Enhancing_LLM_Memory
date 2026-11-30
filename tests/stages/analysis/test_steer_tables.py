"""E5's tables (elm.stages.analysis.steer_tables) on the toy run of test_steer_partial.py: the ranks in the cell and
among the pooled controls, the controls per layer at each strength, and the p of a rank."""

import math

import pandas as pd
import pytest

from elm.stages.analysis import steer_tables
from elm.stages.analysis.results import ALL, COLUMNS, CONTROLS, load_entry

from .test_steer_partial import _run, sid


def test_rank_p():
    assert steer_tables.rank_p(0, 5) == pytest.approx(1 / 6) and steer_tables.rank_p(0, 25) == pytest.approx(1 / 26)
    assert math.isnan(steer_tables.rank_p(math.nan, 5)) and math.isnan(steer_tables.rank_p(0, 0))


def test_ranks_in_the_cell_and_among_the_pooled_controls(tmp_dir):
    c = load_entry(_run(tmp_dir, pool_layers=1), "E5").set_index(["group", "metric", "setting_id"])
    mean_l1 = c.loc[(ALL, "m", sid("real", "c1", "mean", 0, 1, 1))]
    # its cell's controls 0.10, 0.20, 0.30: one reaches 0.25; layers 0-2 pooled: 0.40, 0.30, 0.26 reach it
    assert (mean_l1["rank_in_cell"], mean_l1["n_controls_in_cell"], mean_l1["p_cell"]) == (1, 3, pytest.approx(0.5))
    assert (mean_l1["rank_pooled"], mean_l1["n_controls_pooled"], mean_l1["p_pooled"]) == (3, 9, pytest.approx(0.4))
    assert mean_l1["pooled_layers"] == "0;1;2"
    pca_l1 = c.loc[(ALL, "m", sid("real", "c1", "pca", 0, 1, 1))]
    assert (pca_l1["rank_pooled"], pca_l1["p_pooled"], pca_l1["p_cell"]) == (0, pytest.approx(0.1), pytest.approx(0.25))
    mean_l0 = c.loc[(ALL, "m", sid("real", "c1", "mean", 0, 0, 1))]
    assert (mean_l0["n_controls_pooled"], mean_l0["pooled_layers"]) == (6, "0;1")      # layer 2 is 2 away
    x2 = c.loc[(ALL, "m", sid("real", "c1", "mean", 0, 0, 2))]
    assert (x2["n_controls_pooled"], x2["pooled_layers"]) == (3, "0")                  # strength 2 is never pooled with 1
    info = c.loc[(ALL, "info", sid("real", "c1", "mean", 0, 1, 1))]
    assert info["n_controls_in_cell"] == 2                                             # the NaN control is left out
    wide = load_entry(_run(tmp_dir / "wide", pool_layers=2), "E5")
    assert wide.set_index(["group", "metric", "setting_id"]).loc[(ALL, "m", sid("real", "c1", "mean", 0, 0, 1)), "n_controls_pooled"] == 9


def test_controls_per_layer_at_each_strength(tmp_dir):
    t = load_entry(_run(tmp_dir), "E5", CONTROLS)
    x1 = t[(t["group"] == ALL) & (t["metric"] == "m") & (t["strength"] == 1)].set_index("layer")
    assert list(x1.index) == [0, 1, 2] and list(x1["n_controls"]) == [3, 3, 3]
    assert x1.loc[1, "control_mean"] == pytest.approx(0.2) and x1.loc[1, "control_max"] == pytest.approx(0.3)
    assert x1.loc[2, "random_mean"] == pytest.approx(0.15) and x1.loc[2, "shuffled_mean"] == pytest.approx(0.26)
    assert x1.loc[0, "control_sd"] == pytest.approx(pd.Series([0.0, 0.05, 0.40]).std())


def test_ranks_follow_the_metric_direction_and_stay_integers():
    """Gemini audit AC-1 in E5 (code-review of 7957af0..415c8aa: a sign hard-coded to +1 passed every test): one cell,
    the same effects read as m (larger is better), hr2 (smaller is better) and n_names (neither). The vector's -0.3
    against controls +0.2, -0.1: on m both controls are at least as good (rank 2, p 3/3), on hr2 none (rank 0, it lowers HR2
    most), on n_names no rank. The ranks are nullable integers, so n_names' empty rank keeps the others "2", not "2.0"."""
    base = {"run": "steer/r", "group": ALL, "position": "p1_and_generated", "strength": 1, "layer": 0, "alpha": 0.1, "n": 10,
            "ci_low": math.nan, "ci_high": math.nan}
    rows = []
    for metric in ("m", "hr2", "n_names"):
        for sid, kind, method, agg, sign, effect in (("v", "real", "c1", "mean", 1, -0.3), ("r1", "random", "none", "none", 1, 0.2),
                                                     ("r2", "random", "none", "none", 1, -0.1)):
            rows.append({**base, "metric": metric, "setting_id": sid, "kind": kind, "method": method, "aggregation": agg,
                         "sign": sign, "effect": effect})
    cells = {"steer/r": [(0, 0.1, "p1_and_generated")]}
    t = steer_tables.cells_table(pd.DataFrame(rows), cells, 2, ["m", "hr2", "n_names"]).set_index("metric")
    assert list(t.index) == ["m", "hr2", "n_names"] and list(t.columns) == [c for c in COLUMNS["E5"] if c != "metric"]
    assert (t.loc["m", "rank_in_cell"], t.loc["m", "rank_pooled"], t.loc["m", "p_cell"]) == (2, 2, pytest.approx(1.0))
    assert (t.loc["hr2", "rank_in_cell"], t.loc["hr2", "rank_pooled"], t.loc["hr2", "p_cell"]) == (0, 0, pytest.approx(1 / 3))
    assert pd.isna(t.loc["n_names", "rank_in_cell"]) and pd.isna(t.loc["n_names", "rank_pooled"]) and math.isnan(t.loc["n_names", "p_cell"])
    assert all(str(t[c].dtype) == "Int64" for c in steer_tables.RANK_COLUMNS)
    written = t.reset_index().to_csv(index=False, float_format="%.6g").splitlines()
    assert [line.split(",")[list(COLUMNS["E5"]).index("rank_in_cell")] for line in written[1:]] == ["2", "0", ""]
