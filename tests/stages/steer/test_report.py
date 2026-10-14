"""The summary of a steer run (elm.stages.steer.report) on a hand-written scores table: effects against the
baseline, z against the controls of the cell and of the run, the rank, the bar, and the keep rule."""

import json
import math

import pandas as pd
import pytest

from elm.common import runs
from elm.stages.steer import report
from elm.stages.steer.results import BASELINE, KEPT_FILE, SCORE, SCORES_FILE, SUMMARY_COLUMNS, load_summary
from elm.stages.steer.settings import Setting, baseline_dict

V = Setting("real", "c1", "mean", 0, 4, 0.1, "p1_and_generated", 1)
W = Setting("real", "c2", "pca", 0, 8, 0.2, "p1_and_generated", 1)
CONTROLS = [Setting("random", "none", "none", k, 4, 0.1, "p1_and_generated", 1) for k in (1, 2, 3)]
CONTROLS8 = [Setting("random", "none", "none", k, 8, 0.2, "p1_and_generated", 1) for k in (1, 2)]
GRID = [baseline_dict(), V.to_dict(), W.to_dict(), *[c.to_dict() for c in CONTROLS + CONTROLS8]]
EFFECTS = {V.setting_id: 1.0, W.setting_id: 0.2, CONTROLS[0].setting_id: 0.1, CONTROLS[1].setting_id: 0.2, CONTROLS[2].setting_id: 0.3,
           CONTROLS8[0].setting_id: 0.5, CONTROLS8[1].setting_id: -0.1}


def _rows(papers=("a", "b", "c")):
    rows = []
    for i, pid in enumerate(papers):
        base = float(i)
        rows.append({"paper_id": pid, "setting_id": BASELINE, "margin_all": base, "margin_pos1": base})
        for sid, e in EFFECTS.items():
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
    pooled = [0.1, 0.2, 0.3, 0.5, -0.1]
    mean, sd = sum(pooled) / 5, pd.Series(pooled).std(ddof=1)
    assert m.loc[V.setting_id, "z_pooled"] == pytest.approx((1.0 - mean) / sd)
    assert m.loc[CONTROLS[2].setting_id, "z_cell"] == pytest.approx((0.3 - 0.15) / pd.Series([0.1, 0.2]).std(ddof=1))   # the other controls
    assert m.loc[CONTROLS[2].setting_id, "rank_in_cell"] == 0 and m.loc[CONTROLS[2].setting_id, "n_controls_in_cell"] == 2
    assert t[t["metric"] == "margin_pos1"].set_index("setting_id").loc[V.setting_id, "effect"] == pytest.approx(-1.0)
    assert report.effects_table(pd.DataFrame(), GRID, ["margin_all"]).empty


def test_keep_rule_and_summarize(tmp_dir):
    t = report.effects_table(_rows(), GRID, ["margin_all"])
    kept = report.keep_settings(t, {"metric": "margin_all", "beats_all_controls": True, "top_cells": 8}, SCORE)
    assert [s["setting_id"] for s in kept["settings"]] == [V.setting_id] and kept["metric"] == "margin_all"
    assert kept["settings"][0]["layer"] == 4 and kept["settings"][0]["effect"] == pytest.approx(1.0)
    loose = report.keep_settings(t, {"beats_all_controls": False, "top_settings": 1}, SCORE)
    assert [s["setting_id"] for s in loose["settings"]] == [V.setting_id] and loose["rule"]["top_settings"] == 1
    one_cell = report.keep_settings(t, {"beats_all_controls": False, "top_cells": 1}, SCORE)
    assert [s["setting_id"] for s in one_cell["settings"]] == [V.setting_id]
    both = report.keep_settings(t, {"beats_all_controls": False}, SCORE)
    assert [s["setting_id"] for s in both["settings"]] == [V.setting_id, W.setting_id]            # sorted by z_pooled
    # summarize writes the files from a run folder
    (tmp_dir / "grid.json").write_text(json.dumps(GRID), encoding="utf-8")
    (tmp_dir / SCORES_FILE).write_text("\n".join(json.dumps(r) for r in _rows().to_dict("records")) + "\n", encoding="utf-8")
    runs.write_run_card(tmp_dir, step="steer", model="tiny", status="started", settings={"mode": SCORE})
    summary, kept = report.summarize(tmp_dir, SCORE, {"metric": "margin_all", "beats_all_controls": True}, n_papers=3)
    assert tuple(load_summary(tmp_dir, SCORE).columns) == SUMMARY_COLUMNS and len(summary) == len(GRID) * 2   # the two metrics the rows hold
    assert json.loads((tmp_dir / KEPT_FILE).read_text())["settings"][0]["setting_id"] == V.setting_id
    card = runs.read_run_card(tmp_dir)
    assert card["status"] == "complete" and card["n_settings"] == len(GRID) - 1 and V.setting_id in card["one_line_result"]
    assert "## Top settings" in (tmp_dir / "README.md").read_text(encoding="utf-8")
