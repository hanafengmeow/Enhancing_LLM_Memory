"""The summary of a steer run (elm.stages.steer.report) on hand-written rows: effects against the baseline on
the known papers, z against the setting's own controls in its cell and in the run, the rank, the bar, the
eligibility of +v only, the sign table, the per-group summaries, the cut-off table by team size, the settings
tried over a chain of runs, and the same numbers from the score shards as from a rows file (one accumulator)."""

import json
import math
from dataclasses import replace

import pandas as pd
import pytest

from elm.common import runs
from elm.common.config import ConfigError
from elm.stages.steer import report
from elm.stages.steer.results import (ANSWERS, BASELINE, CUT_OFF_COLUMNS, CUT_OFF_FILE, FIRST_NAME, FIRST_NAMES_FILE,
                                      GROUP_SUMMARY_COLUMNS, KEPT_FILE, SCORE, SIGN_COLUMNS, SUMMARY_COLUMNS, effects_by_group,
                                      load_cut_offs, load_summary, load_summary_by_group, sign_file)
from elm.stages.steer.settings import Setting, baseline_dict
from elm.stages.steer.shards import ScoreStore

from .conftest import CONTROLS, CTRL6, EFFECTS, EFFECTS16, GRID, GRID16, REAL10, SETTINGS, V, V_MINUS, W, selection_table, stats_of, toy_rows


def test_selection_table_z_rank_and_bar():
    t = selection_table(toy_rows(), GRID, ["margin_all", "margin_pos1"])
    assert tuple(t.columns) == SUMMARY_COLUMNS and set(t["metric"]) == {"margin_all", "margin_pos1"}
    m = t[t["metric"] == "margin_all"].set_index("setting_id")
    assert m.loc[BASELINE, "effect"] == 0 and m.loc[BASELINE, "n"] == 3 and math.isnan(m.loc[BASELINE, "z_cell"])
    assert m.loc[V.setting_id, "effect"] == pytest.approx(1.0) and m.loc[V.setting_id, "n"] == 3
    assert m.loc[V.setting_id, "z_cell"] == pytest.approx((1.0 - 0.2) / 0.1) and m.loc[V.setting_id, "rank_in_cell"] == 0
    assert m.loc[V.setting_id, "n_controls_in_cell"] == 3 and bool(m.loc[V.setting_id, "beats_all_controls"])
    assert m.loc[V.setting_id, "bar"] == pytest.approx(0.5) and bool(m.loc[V.setting_id, "above_bar"])
    assert m.loc[W.setting_id, "rank_in_cell"] == 1 and not bool(m.loc[W.setting_id, "beats_all_controls"]) and not bool(m.loc[W.setting_id, "above_bar"])
    assert m["eligible"].astype(bool).tolist() == [False, True, False, True, False, False, False, False, False]   # +v real only
    assert m.loc[V_MINUS.setting_id, "z_cell"] == pytest.approx((2.0 - 0.2) / 0.1) and m["unknown_z_cell"].isna().all()   # -v reported, not in the bar
    pooled = [0.1, 0.2, 0.3, 0.5, -0.1]
    mean, sd = sum(pooled) / 5, pd.Series(pooled).std(ddof=1)
    assert m.loc[V.setting_id, "z_pooled"] == pytest.approx((1.0 - mean) / sd)
    assert m.loc[CONTROLS[2].setting_id, "z_cell"] == pytest.approx((0.3 - 0.15) / pd.Series([0.1, 0.2]).std(ddof=1))   # the other controls
    assert m.loc[CONTROLS[2].setting_id, "rank_in_cell"] == 0 and m.loc[CONTROLS[2].setting_id, "n_controls_in_cell"] == 2
    assert t[t["metric"] == "margin_pos1"].set_index("setting_id").loc[V.setting_id, "effect"] == pytest.approx(-1.0)
    assert m.index.tolist() == [g["setting_id"] for g in GRID]                                   # the grid's order
    assert report.summary_from_stats(pd.DataFrame(), GRID).empty


def test_rank_and_bar_follow_the_metric_direction():
    """Gemini audit AC-1 (2026-11-30): margin_pos1 falls exactly as margin_all rises on the toy rows (v: -1.0, its
    controls -0.1 to -0.5). Read as HR2, where a fall is the gain, the rank, the bar and above_bar must be those of
    margin_all mirrored: v beats every control and clears the bar -0.5 (the old code gave it the worst rank and
    the bar +0.1). Read as n_names, neither better nor worse: no rank, no bar, never above it."""
    stats = stats_of(toy_rows(), ["margin_all", "margin_pos1"])[""]
    up = report.summary_from_stats(stats[stats["metric"] == "margin_all"], GRID).set_index("setting_id")
    for name in ("hr2", "n_names"):
        down = stats[stats["metric"] == "margin_pos1"].assign(metric=name)
        t = report.summary_from_stats(down, GRID).set_index("setting_id")
        if name == "hr2":
            assert t["rank_in_cell"].equals(up["rank_in_cell"]) and t["above_bar"].equals(up["above_bar"])
            assert t["beats_all_controls"].equals(up["beats_all_controls"]) and t.loc[V.setting_id, "bar"] == pytest.approx(-0.5)
        else:
            eligible = t[t["eligible"].astype(bool)]
            assert eligible["rank_in_cell"].isna().all() and eligible["bar"].isna().all() and not eligible["above_bar"].astype(bool).any()


def test_a_setting_counts_only_against_its_own_controls():
    """Plan v3 section 1.6 (audit STE-F8, CFG-M1): in a cell holding a c1 and a c2 vector, the c1 setting's controls
    are the random directions and the c1 shuffled vectors, never c2's; its bar is the best of its own controls in any
    cell. Here c2's shuffled vectors reach 0.9 and 1.2: they would have sunk c1 (effect 1.0) and lifted its bar."""
    c1 = Setting("real", "c1", "mean", 0, 4, 0.1, "all", 1)
    c2 = Setting("real", "c2", "mean", 0, 4, 0.1, "all", 1)
    rnd = [Setting("random", "none", "none", k, 4, 0.1, "all", 1) for k in (1, 2)]
    sh1 = [Setting("shuffled", "c1", "mean", k, 4, 0.1, "all", 1) for k in (1, 2)]
    sh2 = [Setting("shuffled", "c2", "mean", k, 4, 0.1, "all", 1) for k in (1, 2)]
    effects = {c1.setting_id: 1.0, c2.setting_id: 1.5, rnd[0].setting_id: 0.1, rnd[1].setting_id: 0.3,
               sh1[0].setting_id: 0.2, sh1[1].setting_id: 0.4, sh2[0].setting_id: 0.9, sh2[1].setting_id: 1.2}
    grid = [baseline_dict(), *[s.to_dict() for s in [c1, c2, *rnd, *sh1, *sh2]]]
    m = selection_table(toy_rows(effects=effects), grid, ["margin_all"]).set_index("setting_id")
    own1 = [0.1, 0.3, 0.2, 0.4]
    assert m.loc[c1.setting_id, "n_controls_in_cell"] == 4 and m.loc[c1.setting_id, "rank_in_cell"] == 0
    assert m.loc[c1.setting_id, "z_cell"] == pytest.approx((1.0 - sum(own1) / 4) / pd.Series(own1).std(ddof=1))
    assert m.loc[c1.setting_id, "bar"] == pytest.approx(0.4) and bool(m.loc[c1.setting_id, "above_bar"])
    assert m.loc[c2.setting_id, "bar"] == pytest.approx(1.2) and m.loc[c2.setting_id, "rank_in_cell"] == 0
    assert m.loc[rnd[1].setting_id, "n_controls_in_cell"] == 1                                    # a random direction: the random ones
    assert m.loc[sh2[0].setting_id, "n_controls_in_cell"] == 3                                    # a c2 control: random + the other c2


def test_summarize_writes_every_file(tmp_dir):
    t = selection_table(toy_rows(), GRID, ["margin_all"])
    sign = report.sign_table(t)
    assert tuple(sign.columns) == SIGN_COLUMNS and len(sign) == 1 and sign.iloc[0]["setting_id"] == V.setting_id
    assert sign.iloc[0][["effect_plus", "effect_minus", "difference", "minus_setting_id"]].tolist() == [1.0, 2.0, -1.0, V_MINUS.setting_id]
    # summarize writes the files from a run folder (score mode: from the shards), on the known papers only
    (tmp_dir / "grid.json").write_text(json.dumps(GRID), encoding="utf-8")
    ScoreStore(tmp_dir, SETTINGS).append(toy_rows().to_dict("records"))
    runs.write_run_card(tmp_dir, step="steer", model="tiny", status="started", settings={"mode": SCORE})
    summary, kept = report.summarize(tmp_dir, SCORE, {"metric": "margin_all", "beats_all_controls": True}, {"a": "known", "b": "recalled", "c": "unknown"})
    assert tuple(load_summary(tmp_dir, SCORE).columns) == SUMMARY_COLUMNS and len(summary) == len(GRID) * 2   # the two metrics the rows hold
    assert (summary["n"] == 1).all()                                                                 # one known paper
    assert summary.set_index(["setting_id", "metric"]).loc[(V.setting_id, "margin_all"), "unknown_z_cell"] == pytest.approx(8.0)   # the same constants on paper c
    by_group = load_summary_by_group(tmp_dir, SCORE)
    assert tuple(by_group.columns) == GROUP_SUMMARY_COLUMNS and set(by_group["group"]) == {"known", "recalled", "unknown"}
    assert len(by_group) == 3 * len(GRID) * 2 and (by_group["n"] == 1).all()
    assert pd.read_csv(tmp_dir / sign_file(SCORE))["setting_id"].tolist() == [V.setting_id] * 2
    assert json.loads((tmp_dir / KEPT_FILE).read_text())["settings"][0]["setting_id"] == V.setting_id
    assert kept["bar"] == {"c1": pytest.approx(0.5), "c2": pytest.approx(0.5)} and not (tmp_dir / CUT_OFF_FILE).exists()
    card = runs.read_run_card(tmp_dir)
    assert card["status"] == "complete" and card["n_settings"] == len(GRID) - 1 and V.setting_id in card["one_line_result"]
    assert card["n_papers"] == 3 and card["n_known_papers"] == 1 and card["n_papers_by_group"] == {"known": 1, "recalled": 1, "unknown": 1}
    assert card["n_kept"] == 1 and card["kept_reason"] is None and card["keep_note"] is None and card["n_settings_tried"] == 2
    text = (tmp_dir / "README.md").read_text(encoding="utf-8")
    assert "## Top settings" in text and "KNOWN papers only (1 of 3)" in text and "+v against -v" in text
    # no known paper: an empty selection table, nothing kept, a WARNING with the reason, the run still completes
    summary0, kept0 = report.summarize(tmp_dir, SCORE, None, {"a": "recalled"})
    assert summary0.empty and kept0["settings"] == [] and runs.read_run_card(tmp_dir)["n_known_papers"] == 0
    assert kept0["n_kept"] == 0 and kept0["reason"] == "no known paper in the run: the selection table is empty"
    assert runs.read_run_card(tmp_dir)["n_kept"] == 0 and "WARNING" in runs.read_run_card(tmp_dir)["one_line_result"]


def test_a_first_name_run_keeps_on_its_own_metric_and_an_empty_keep_warns(tmp_dir, capsys):
    """A first_name run measures first_is_any_true and fa1 (the panel's names): a keep metric of the score mode is
    refused (audit STE-F13; it used to fall back silently); with the bar required and every real setting below it,
    0 settings are kept with a WARNING and the reason in run.json."""
    rows = []
    for pid in ("a", "b"):
        rows.append({"paper_id": pid, "setting_id": BASELINE, "first_name": "x", "first_is_any_true": 0, "fa1": 0, "batch_id": "x"})
        for sid, e in EFFECTS.items():
            rows += [{"paper_id": pid, "setting_id": sid, "first_name": "x", "first_is_any_true": int(e > 0.25) * (1 if sid != V.setting_id else 0),
                      "fa1": 0, "batch_id": "x"}]
    (tmp_dir / FIRST_NAMES_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (tmp_dir / "grid.json").write_text(json.dumps(GRID), encoding="utf-8")
    runs.write_run_card(tmp_dir, step="steer", model="tiny", status="started", settings={"mode": FIRST_NAME})
    with pytest.raises(ConfigError, match="not measured in mode 'first_name'"):
        report.summarize(tmp_dir, FIRST_NAME, {"metric": "margin_all"}, {"a": "known", "b": "known"})
    summary, kept = report.summarize(tmp_dir, FIRST_NAME, {"metric": "first_is_any_true", "require_above_bar": True, "top_settings": 3},
                                     {"a": "known", "b": "known"})
    out = capsys.readouterr().out
    assert kept["metric"] == "first_is_any_true" and kept["note"] is None
    assert kept["n_kept"] == 0 and "above the bar" in kept["reason"] and "[steer] WARNING: 0 settings kept while 2 real settings ran" in out
    card = runs.read_run_card(tmp_dir)
    assert card["n_kept"] == 0 and card["kept_reason"] == kept["reason"] and "WARNING" in card["one_line_result"]
    assert "nothing kept" in card["result_sentences"][2]
    assert json.loads((tmp_dir / KEPT_FILE).read_text())["bar"] == {"c1": 1.0, "c2": 1.0}         # the controls at 0.3 and 0.5 reach 1


def test_the_score_shards_and_a_rows_file_give_the_same_numbers(tmp_dir):
    """One accumulator (results.accumulate_effects, audit DUP-I12): the same rows streamed from the score shards and
    from a rows file give the same aggregates per group; a repeated row counts once, a missing value is left out."""
    rows = toy_rows(papers=("a", "b", "c", "d"), effects=EFFECTS16)
    rows.loc[(rows["paper_id"] == "d") & (rows["setting_id"] == REAL10[0].setting_id), "margin_all"] = None   # a missing value
    groups = {"a": "known", "b": "known", "c": "unknown", "d": "recalled"}
    store = ScoreStore(tmp_dir, REAL10 + CTRL6)
    store.append(rows.to_dict("records"))
    store.append(rows[rows["paper_id"] == "a"].to_dict("records"))                               # a repeated paper counts once
    assert len(store.shard_of) == len(GRID16) and len(set(store.shard_of.values())) == 1 + 5        # the baseline + 5 layers
    (tmp_dir / FIRST_NAMES_FILE).write_text("".join(json.dumps(r) + "\n" for r in json.loads(rows.to_json(orient="records"))) * 2,
                                            encoding="utf-8")
    shards = effects_by_group(tmp_dir, SCORE, ["margin_all", "margin_pos1"], groups)
    in_file = effects_by_group(tmp_dir, FIRST_NAME, ["margin_all", "margin_pos1"], groups)
    in_memory = stats_of(rows, ["margin_all", "margin_pos1"], groups)
    assert set(shards) == set(in_file) == set(in_memory) == {"known", "unknown", "recalled"}
    for g in shards:
        a, b, c = (x[g].sort_values(["metric", "setting_id"]).reset_index(drop=True) for x in (shards, in_file, in_memory))
        pd.testing.assert_frame_equal(a, b, check_dtype=False)
        pd.testing.assert_frame_equal(a, c, check_dtype=False)
    t = shards["recalled"].set_index(["setting_id", "metric"])
    assert t.loc[(REAL10[0].setting_id, "margin_all"), "n"] == 0 and t.loc[(BASELINE, "margin_all"), "n"] == 1
    assert (shards["known"]["n"] <= 2).all() and effects_by_group(tmp_dir, SCORE, ["margin_all"], {"zzz": "known"}) == {}


def test_cut_off_share_by_team_size(tmp_dir):
    """Plan v3 section 8: the cut-off class (the token limit hit) by team size, with the re-run's outcome."""
    s = Setting("real", "c1", "mean", 0, 1, 0.1, "all", 1)
    grid = [baseline_dict(), s.to_dict()]
    rows = pd.DataFrame([
        {"paper_id": "a", "setting_id": BASELINE, "finish_reason": "length", "finish_reason_rerun": "stop"},
        {"paper_id": "b", "setting_id": BASELINE, "finish_reason": "stop", "finish_reason_rerun": None},
        {"paper_id": "c", "setting_id": BASELINE, "finish_reason": "length", "finish_reason_rerun": "length"},
        {"paper_id": "a", "setting_id": s.setting_id, "finish_reason": "stop", "finish_reason_rerun": None},
        {"paper_id": "a", "setting_id": s.setting_id, "finish_reason": "stop", "finish_reason_rerun": None}])   # written twice: once
    t = report.cut_off_table(iter(rows.to_dict("records")), grid, {"a": "known", "b": "known", "c": "recalled"}, {"a": 12, "b": 12, "c": 30})
    assert tuple(t.columns) == CUT_OFF_COLUMNS
    assert t.to_dict("records") == [
        {"setting_id": BASELINE, "group": "known", "n_authors": 12, "n": 2, "n_cut_off": 1, "cut_off_share": 0.5, "n_rerun": 1, "n_cut_off_rerun": 0},
        {"setting_id": BASELINE, "group": "recalled", "n_authors": 30, "n": 1, "n_cut_off": 1, "cut_off_share": 1.0, "n_rerun": 1, "n_cut_off_rerun": 1},
        {"setting_id": s.setting_id, "group": "known", "n_authors": 12, "n": 1, "n_cut_off": 0, "cut_off_share": 0.0, "n_rerun": 0, "n_cut_off_rerun": 0}]
    assert report.cut_off_table(iter(()), grid, {}, {}).empty
    no_rerun = [{k: v for k, v in r.items() if k != "finish_reason_rerun"} for r in rows.to_dict("records")]   # a run without re-runs
    assert report.cut_off_table(no_rerun, grid, {"a": "known", "b": "known", "c": "recalled"}, {"a": 12, "b": 12, "c": 30})["n_rerun"].eq(0).all()
    # summarize writes it in answers mode
    answers = [{"paper_id": r["paper_id"], "setting_id": r["setting_id"], "finish_reason": r["finish_reason"],
                "finish_reason_rerun": r["finish_reason_rerun"], "info": 0.5} for r in rows.to_dict("records")]
    (tmp_dir / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in answers), encoding="utf-8")
    (tmp_dir / "grid.json").write_text(json.dumps(grid), encoding="utf-8")
    runs.write_run_card(tmp_dir, step="steer", model="tiny", status="started", settings={"mode": ANSWERS})
    report.summarize(tmp_dir, ANSWERS, {"metric": "info"}, {"a": "known", "b": "known", "c": "recalled"}, {"a": 12, "b": 12, "c": 30})
    assert len(load_cut_offs(tmp_dir)) == 3 and "## Cut-off share by team size" in (tmp_dir / "README.md").read_text()


def test_settings_tried_count_every_run_of_the_chain(tmp_dir):
    """research.md: an effect is reported with the number of settings it was chosen from: the distinct eligible
    settings of the run and of every run it continued (from_run, followed back)."""
    a = [Setting("real", "c1", "mean", 0, L, 0.1, "all", 1) for L in range(4)]
    for name, settings, from_run in (("screen_a", a, None), ("screen_b", [a[0], a[1], replace(a[1], sign=-1)], "screen_a"),
                                     ("tune", [a[0]], "screen_b")):
        d = tmp_dir / name
        d.mkdir()
        (d / "grid.json").write_text(json.dumps([baseline_dict(), *[s.to_dict() for s in settings]]), encoding="utf-8")
        runs.write_run_card(d, settings={"from_run": str(tmp_dir / from_run) if from_run else None})
    assert report.n_settings_tried(tmp_dir / "tune") == 4 and report.n_settings_tried(tmp_dir / "screen_a") == 4
    assert report.n_settings_tried(tmp_dir / "screen_b") == 4
