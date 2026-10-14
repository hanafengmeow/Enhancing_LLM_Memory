"""The summary of a steer run (elm.stages.steer.report) on a hand-written scores table: effects against the
baseline on the target papers, z against the controls of the cell and of the run, the rank, the bar, the
eligibility of +v only, the sign table, the per-group summaries, the keep rules (top and spread) and the
same numbers from the score shards as from one table."""

import json
import math

import pandas as pd
import pytest

from elm.common import runs
from elm.stages.steer import report
from elm.stages.steer.results import (BASELINE, GROUP_SUMMARY_COLUMNS, KEPT_FILE, SCORE, SIGN_COLUMNS, SUMMARY_COLUMNS,
                                      load_sign_table, load_summary, load_summary_by_group, score_effects, score_effects_by_group)
from elm.stages.steer.settings import Setting, baseline_dict
from elm.stages.steer.shards import ScoreStore

V = Setting("real", "c1", "mean", 0, 4, 0.1, "p1_and_generated", 1)
V_MINUS = Setting("real", "c1", "mean", 0, 4, 0.1, "p1_and_generated", -1)
W = Setting("real", "c2", "pca", 0, 8, 0.2, "p1_and_generated", 1)
CONTROLS = [Setting("random", "none", "none", k, 4, 0.1, "p1_and_generated", 1) for k in (1, 2, 3)]
CONTROLS8 = [Setting("random", "none", "none", k, 8, 0.2, "p1_and_generated", 1) for k in (1, 2)]
SETTINGS = [V, V_MINUS, W, *CONTROLS, *CONTROLS8]
GRID = [baseline_dict(), *[s.to_dict() for s in SETTINGS]]
EFFECTS = {V.setting_id: 1.0, V_MINUS.setting_id: 2.0, W.setting_id: 0.2, CONTROLS[0].setting_id: 0.1, CONTROLS[1].setting_id: 0.2,
           CONTROLS[2].setting_id: 0.3, CONTROLS8[0].setting_id: 0.5, CONTROLS8[1].setting_id: -0.1}   # -v "wins" but is never eligible
TARGETS = {"a": "target", "b": "target", "c": "target"}


def _rows(papers=("a", "b", "c"), effects=EFFECTS):
    rows = []
    for i, pid in enumerate(papers):
        base = float(i)
        rows.append({"paper_id": pid, "setting_id": BASELINE, "margin_all": base, "margin_pos1": base})
        for sid, e in effects.items():
            rows.append({"paper_id": pid, "setting_id": sid, "margin_all": base + e, "margin_pos1": base - e})
    return pd.DataFrame(rows)


def test_effects_table_z_rank_and_bar():
    t = report.effects_table(_rows(), GRID, ["margin_all", "margin_pos1"])
    assert tuple(t.columns) == SUMMARY_COLUMNS and set(t["metric"]) == {"margin_all", "margin_pos1"}
    m = t[t["metric"] == "margin_all"].set_index("setting_id")
    assert m.loc[BASELINE, "effect"] == 0 and m.loc[BASELINE, "n"] == 3 and math.isnan(m.loc[BASELINE, "z_cell"])
    assert m.loc[V.setting_id, "effect"] == pytest.approx(1.0) and m.loc[V.setting_id, "n"] == 3
    assert m.loc[V.setting_id, "z_cell"] == pytest.approx((1.0 - 0.2) / 0.1) and m.loc[V.setting_id, "rank_in_cell"] == 0
    assert m.loc[V.setting_id, "n_controls_in_cell"] == 3 and bool(m.loc[V.setting_id, "beats_all_controls"])
    assert m.loc[V.setting_id, "bar"] == pytest.approx(0.5) and bool(m.loc[V.setting_id, "above_bar"])
    assert m.loc[W.setting_id, "rank_in_cell"] == 1 and not bool(m.loc[W.setting_id, "beats_all_controls"]) and not bool(m.loc[W.setting_id, "above_bar"])
    assert m["eligible"].astype(bool).tolist() == [False, True, False, True, False, False, False, False, False]   # +v real only
    assert m.loc[V_MINUS.setting_id, "z_cell"] == pytest.approx((2.0 - 0.2) / 0.1) and m["control_z_cell"].isna().all()   # -v reported, not in the bar
    assert m.loc[V.setting_id, "bar"] == pytest.approx(0.5)
    pooled = [0.1, 0.2, 0.3, 0.5, -0.1]
    mean, sd = sum(pooled) / 5, pd.Series(pooled).std(ddof=1)
    assert m.loc[V.setting_id, "z_pooled"] == pytest.approx((1.0 - mean) / sd)
    assert m.loc[CONTROLS[2].setting_id, "z_cell"] == pytest.approx((0.3 - 0.15) / pd.Series([0.1, 0.2]).std(ddof=1))   # the other controls
    assert m.loc[CONTROLS[2].setting_id, "rank_in_cell"] == 0 and m.loc[CONTROLS[2].setting_id, "n_controls_in_cell"] == 2
    assert t[t["metric"] == "margin_pos1"].set_index("setting_id").loc[V.setting_id, "effect"] == pytest.approx(-1.0)
    assert m.index.tolist() == [g["setting_id"] for g in GRID]                                   # the grid's order
    assert report.effects_table(pd.DataFrame(), GRID, ["margin_all"]).empty


def test_keep_rule_top_and_summarize(tmp_dir):
    t = report.effects_table(_rows(), GRID, ["margin_all"])
    kept = report.keep_settings(t, {"metric": "margin_all", "beats_all_controls": True, "top_cells": 8}, SCORE)
    assert [s["setting_id"] for s in kept["settings"]] == [V.setting_id] and kept["metric"] == "margin_all" and kept["rule"]["rule"] == "top"
    assert kept["settings"][0]["layer"] == 4 and kept["settings"][0]["effect"] == pytest.approx(1.0)
    assert kept["settings"][0]["rank"] == 1 and kept["settings"][0]["band"] is None
    loose = report.keep_settings(t, {"top_settings": 1}, SCORE)                                   # beats_all_controls is off by default
    assert [s["setting_id"] for s in loose["settings"]] == [V.setting_id] and loose["rule"]["top_settings"] == 1
    assert loose["rule"]["beats_all_controls"] is False and loose["rule"]["top_cells"] == 16
    one_cell = report.keep_settings(t, {"top_cells": 1}, SCORE)
    assert [s["setting_id"] for s in one_cell["settings"]] == [V.setting_id]                        # the cell with the best z_cell
    both = report.keep_settings(t, {}, SCORE)
    assert [s["setting_id"] for s in both["settings"]] == [V.setting_id, W.setting_id]            # sorted by z_cell; -v never kept
    assert [s["rank"] for s in both["settings"]] == [1, 4]                                         # by effect among eligible + controls: 1.0, 0.5, 0.3, then W's 0.2 before the control's 0.2 (grid order)
    assert [s["setting_id"] for s in report.keep_settings(t, {"top_settings": 10}, SCORE)["settings"]] == [V.setting_id, W.setting_id]
    with pytest.raises(ValueError, match="keep.rule"):
        report.keep_settings(t, {"rule": "best"}, SCORE)
    # the sign table: +v next to its -v
    sign = report.sign_table(t)
    assert tuple(sign.columns) == SIGN_COLUMNS and len(sign) == 1 and sign.iloc[0]["setting_id"] == V.setting_id
    assert sign.iloc[0][["effect_plus", "effect_minus", "difference", "minus_setting_id"]].tolist() == [1.0, 2.0, -1.0, V_MINUS.setting_id]
    # summarize writes the files from a run folder (score mode: from the shards), on the target papers only
    (tmp_dir / "grid.json").write_text(json.dumps(GRID), encoding="utf-8")
    ScoreStore(tmp_dir, SETTINGS).append(_rows().to_dict("records"))
    runs.write_run_card(tmp_dir, step="steer", model="tiny", status="started", settings={"mode": SCORE})
    summary, kept = report.summarize(tmp_dir, SCORE, {"metric": "margin_all", "beats_all_controls": True}, {"a": "target", "b": "guard", "c": "control"})
    assert tuple(load_summary(tmp_dir, SCORE).columns) == SUMMARY_COLUMNS and len(summary) == len(GRID) * 2   # the two metrics the rows hold
    assert (summary["n"] == 1).all()                                                                 # one target paper
    assert summary.set_index(["setting_id", "metric"]).loc[(V.setting_id, "margin_all"), "control_z_cell"] == pytest.approx(8.0)   # the same constants on paper c
    by_group = load_summary_by_group(tmp_dir, SCORE)
    assert tuple(by_group.columns) == GROUP_SUMMARY_COLUMNS and set(by_group["group"]) == {"target", "guard", "control"}
    assert len(by_group) == 3 * len(GRID) * 2 and (by_group["n"] == 1).all()
    assert load_sign_table(tmp_dir, SCORE)["setting_id"].tolist() == [V.setting_id] * 2
    assert json.loads((tmp_dir / KEPT_FILE).read_text())["settings"][0]["setting_id"] == V.setting_id
    card = runs.read_run_card(tmp_dir)
    assert card["status"] == "complete" and card["n_settings"] == len(GRID) - 1 and V.setting_id in card["one_line_result"]
    assert card["n_papers"] == 3 and card["n_target_papers"] == 1 and card["n_papers_by_group"] == {"control": 1, "guard": 1, "target": 1}
    text = (tmp_dir / "README.md").read_text(encoding="utf-8")
    assert "## Top settings" in text and "TARGET papers only (1 of 3)" in text and "+v against -v" in text
    # no target paper: an empty selection table, nothing kept, the run still completes
    summary0, kept0 = report.summarize(tmp_dir, SCORE, None, {"a": "guard"})
    assert summary0.empty and kept0["settings"] == [] and runs.read_run_card(tmp_dir)["n_target_papers"] == 0


# ── the spread rule on a toy ranking ─────────────────────────────────────────

REAL10 = [Setting("real", "c1", "mean", 0, L, a, "p1_and_generated", 1) for L in (0, 4, 8, 12, 16) for a in (0.1, 0.2)]
CTRL6 = [Setting("random", "none", "none", k, L, 0.1, "p1_and_generated", 1) for L in (0, 4) for k in (1, 2, 3)]
GRID16 = [baseline_dict(), *[s.to_dict() for s in REAL10 + CTRL6]]
EFFECTS16 = {**{s.setting_id: 1.0 - 0.1 * i for i, s in enumerate(REAL10)},                       # 1.0, 0.9, ..., 0.1
             **dict(zip([c.setting_id for c in CTRL6], [0.95, 0.55, 0.15, -0.5, 0.0, 0.35]))}


def test_spread_rule_keeps_top_middle_bottom_and_spaced_controls():
    t = report.effects_table(_rows(effects=EFFECTS16), GRID16, ["margin_all"])
    kept = report.keep_settings(t, {"rule": "spread", "metric": "margin_all", "k_top": 2, "k_middle": 2, "k_bottom": 2, "k_controls": 3}, SCORE)
    s = kept["settings"]
    assert kept["rule"]["rule"] == "spread" and len(s) == 9
    assert [x["band"] for x in s] == ["top", "top", "middle", "middle", "bottom", "bottom", "control", "control", "control"]
    real_ids = [r.setting_id for r in REAL10]
    assert [x["setting_id"] for x in s[:6]] == [real_ids[i] for i in (0, 1, 3, 4, 8, 9)]           # best two, around the median, worst two
    assert [x["effect"] for x in s[:6]] == pytest.approx([1.0, 0.9, 0.7, 0.6, 0.2, 0.1])
    assert [x["effect"] for x in s[6:]] == pytest.approx([0.95, 0.35, -0.5])                      # the controls' ranking: first, middle, last
    assert [x["rank"] for x in s] == [1, 3, 5, 6, 12, 14, 2, 10, 16]                             # by effect among all 16 settings
    assert all(x["kind"] == "random" for x in s[6:]) and all(x["kind"] == "real" for x in s[:6])
    assert all(k in s[0] for k in ("layer", "alpha", "position", "z_cell", "z_pooled"))
    # the defaults (4/4/4/4) and an overlap: a setting counts once, in the first band it falls in
    d = report.keep_settings(t, {"rule": "spread"}, SCORE)["settings"]
    assert len(d) == 10 + 4 and [x["band"] for x in d].count("middle") == 2                       # top 4 = ranks 1-4; middle 3-6 -> 5, 6
    big = report.keep_settings(t, {"rule": "spread", "k_top": 20, "k_middle": 20, "k_bottom": 20, "k_controls": 20}, SCORE)["settings"]
    assert len(big) == 16 and len({x["setting_id"] for x in big}) == 16


def test_summary_from_shards_equals_one_table(tmp_dir):
    rows = _rows(papers=("a", "b", "c", "d"), effects=EFFECTS16)
    rows.loc[(rows["paper_id"] == "d") & (rows["setting_id"] == REAL10[0].setting_id), "margin_all"] = None   # a missing value
    one_table = report.effects_table(rows, GRID16, ["margin_all", "margin_pos1"])
    store = ScoreStore(tmp_dir, REAL10 + CTRL6)
    store.append(rows.to_dict("records"))
    store.append(rows[rows["paper_id"] == "a"].to_dict("records"))                               # a repeated paper counts once
    assert len(store.shard_of) == len(GRID16) and len(set(store.shard_of.values())) == 1 + 5        # the baseline + 5 layers (the controls share L0, L4)
    streamed = report.with_control_z(report.summary_from_stats(score_effects(tmp_dir, ["margin_all", "margin_pos1"]), GRID16), None)
    pd.testing.assert_frame_equal(one_table.reset_index(drop=True), streamed.reset_index(drop=True), check_dtype=False)
    m = streamed[streamed["metric"] == "margin_all"].set_index("setting_id")
    assert m.loc[REAL10[0].setting_id, "n"] == 3 and m.loc[BASELINE, "n"] == 4
    # per group in one pass over the shards = stats_from_rows on each group's rows
    groups = {"a": "target", "b": "target", "c": "control", "d": "guard"}
    by_group = score_effects_by_group(tmp_dir, ["margin_all", "margin_pos1"], groups)
    in_memory = report.stats_by_group(rows, ["margin_all", "margin_pos1"], groups)
    assert set(by_group) == set(in_memory) == {"target", "control", "guard"}
    for g in by_group:
        a = by_group[g].sort_values(["metric", "setting_id"]).reset_index(drop=True)
        b = in_memory[g].sort_values(["metric", "setting_id"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b, check_dtype=False)
    assert (by_group["target"]["n"] <= 2).all() and (by_group["control"][by_group["control"]["setting_id"] != BASELINE]["n"] == 1).all()
    assert score_effects_by_group(tmp_dir, ["margin_all"], {"zzz": "target"}) == {}
