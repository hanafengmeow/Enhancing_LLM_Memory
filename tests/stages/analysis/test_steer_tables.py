"""E5's tables (elm.stages.analysis.steer_tables) on the toy run of test_steer_partial.py: the ranks in the cell and
among the pooled controls, the controls per layer at each strength, and the p of a rank."""

import math

import pandas as pd
import pytest

from elm.stages.analysis import steer_tables
from elm.stages.analysis.results import ALL, CONTROLS, load_entry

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


