"""The curves over citation bins with intervals (elm.stages.evaluate.intervals): the table's shape, a hand-checkable
interval, and the controls condition of a real +v setting as the mean over the controls of its cell."""

import math

import pandas as pd
import pytest

from elm.common.config import load_config
from elm.stages.evaluate import intervals, tables
from elm.stages.evaluate.results import BIN_INTERVAL_COLUMNS, CONTROLS, METRIC_COLUMNS, PAPER_TABLE_COLUMNS
from elm.stages.steer.results import BASELINE

LEVEL = load_config()["evaluate"]["ci_level"]


def _rows(values: dict[str, list[float]], bins: list[str], setting_id: str = BASELINE, kind: str = "baseline") -> pd.DataFrame:
    """A tiny per-paper table: one known tune paper per value, every metric at that value, each paper its own block."""
    out = []
    for i, (m, b) in enumerate(zip(values["m"], bins)):
        row = {"run": "steer/x", "paper_id": f"p{i}", "setting_id": setting_id, "kind": kind, "sign": 1 if kind == "real" else 0,
               "group": "known", "citation_bin": b, "part": "tune", "block_id": i, "recall_level": "R0", "mc_team_outcome": "strong",
               "first_author_full_name": 1, "leaks": False, "parse_class": "clean_list", **{k: m for k in METRIC_COLUMNS}}
        out.append(row)
    return pd.DataFrame(out).reindex(columns=list(PAPER_TABLE_COLUMNS))


def test_all_values_equal_give_the_interval_of_the_mean_itself():
    """Three papers of bin 0-2 with m 0 and two of bin 257-512 with m 1: no resample can move the means, so the
    interval is [0, 0] and [1, 1]; n counts the papers with a value."""
    t = intervals.bin_intervals_table(_rows({"m": [0, 0, 0, 1, 1]}, ["0-2", "0-2", "0-2", "257-512", "257-512"]), "all", 50, 0, LEVEL)
    assert tuple(t.columns) == BIN_INTERVAL_COLUMNS and set(t["group"]) == {"all", "known"} and set(t["metric"]) == set(METRIC_COLUMNS)
    m = t[(t["group"] == "known") & (t["metric"] == "m")].set_index("bin")
    assert list(m.index) == ["0-2", "257-512"]                                                      # papers.bins_in_order
    assert m.loc["0-2", ["n", "mean", "ci_low", "ci_high"]].tolist() == [3, 0.0, 0.0, 0.0]
    assert m.loc["257-512", ["n", "mean", "ci_low", "ci_high"]].tolist() == [2, 1.0, 1.0, 1.0]
    assert len(t) == 2 * 2 * len(METRIC_COLUMNS)                                                    # 2 groups x 2 bins x metrics


def test_the_table_on_the_toy_run_has_every_condition_and_the_controls_of_each_plus_setting(toy, paper_rows):
    """The baseline's known papers all have m 0 (interval [0, 0]); v names the true authors of 7 of the 8 known papers
    (m 2 each: the per-bin means are below 2 only in the bin holding the missed paper); the controls condition of v
    holds both random directions of its cell, and of v only (never of -v, which is not tested)."""
    t = intervals.bin_intervals_table(paper_rows, "all", 100, 42, LEVEL, tables.cells_of(toy.grid), tables.controls_of(toy.grid))
    assert tuple(t.columns) == BIN_INTERVAL_COLUMNS and ":" not in "".join(t["group"])
    assert set(t["setting_id"]) == {s["setting_id"] for s in toy.grid} | {f"{toy.v.setting_id}:controls"}
    assert set(t[t["kind"] == CONTROLS]["setting_id"]) == {f"{toy.v.setting_id}:controls"}
    base = t[(t["setting_id"] == BASELINE) & (t["group"] == "known") & (t["metric"] == "m")]
    assert (base[["mean", "ci_low", "ci_high"]] == 0).all().all() and base["n"].sum() == 8
    v = t[(t["setting_id"] == toy.v.setting_id) & (t["group"] == "known") & (t["metric"] == "m")].set_index("bin")
    assert v.loc["0-2", "mean"] == pytest.approx(2 * 4 / 5) and v.loc["257-512", "mean"] == 2.0          # p05 (bin 0-2) is the miss
    assert v.loc["0-2", "ci_low"] <= v.loc["0-2", "mean"] <= v.loc["0-2", "ci_high"] and v.loc["257-512", "ci_low"] == 2.0


def test_the_controls_condition_is_the_mean_over_the_controls_of_the_cell(toy, paper_rows):
    """Per paper and metric, the value of ``v:controls`` equals the mean of the paper's values under v's two random
    directions; the paper's labels are kept, kind is controls; and with the controls removed there is no condition."""
    cells, own = tables.cells_of(toy.grid), tables.controls_of(toy.grid)
    c = intervals.controls_condition(paper_rows, cells, own)
    assert tuple(c.columns) == tuple(paper_rows.columns) and set(c["kind"]) == {CONTROLS} and len(c) == toy.n_steered
    ctrl = paper_rows[paper_rows["setting_id"].isin([k.setting_id for k in toy.controls])]
    want = ctrl.groupby("paper_id")[["m", "info", "d_m"]].mean()
    got = c.set_index("paper_id")[["m", "info", "d_m"]].loc[want.index]
    pd.testing.assert_frame_equal(got.astype(float), want.astype(float), check_names=False)
    labels = paper_rows[paper_rows["setting_id"] == BASELINE].set_index("paper_id")[["group", "citation_bin", "block_id", "leaks"]]
    pd.testing.assert_frame_equal(c.set_index("paper_id")[labels.columns].loc[labels.index], labels, check_dtype=False)
    assert c["sign"].isna().all() and c["parse_class"].isna().all()
    assert intervals.controls_condition(paper_rows[paper_rows["kind"] != "random"], cells, own).empty
    # a bin of the toy: the mean curve of the controls equals the mean of the two controls' bin means (equal paper counts)
    t = intervals.bin_intervals_table(paper_rows, "all", 50, 1, LEVEL, cells, own)
    k = t[(t["group"] == "known") & (t["metric"] == "m") & (t["bin"] == "0-2")].set_index("setting_id")["mean"]
    assert k[f"{toy.v.setting_id}:controls"] == pytest.approx(sum(k[x.setting_id] for x in toy.controls) / 2)
    assert math.isnan(k.get("nothing", math.nan))
