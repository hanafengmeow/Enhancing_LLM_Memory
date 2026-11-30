"""What a steer run leaves for the later stages (elm.stages.steer.results): the constants and their owners, the
rule of a setting's own controls, the loaders, the streamed score shards (a torn tail left out) and the
per-setting aggregates from them, and the import without torch."""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from elm.authorship.metrics.margins import MARGIN_KEYS
from elm.authorship.metrics.panel import PANEL_KEYS, PANEL_METRICS, better_sign
from elm.stages.steer import results

SRC = Path(__file__).resolve().parents[3] / "src"


def test_constants():
    assert results.BASELINE == "baseline" and results.MODES == ("score", "first_name", "answers")
    assert results.ROW_FILES == {"score": "scores", "first_name": "first_names.jsonl", "answers": "answers.jsonl"}
    assert results.summary_file("score") == "summary_score.csv" and results.SCORES_INDEX == "scores/index.json"
    assert set(results.WRITTEN_COLUMNS) == {"grid.json", "scores/<shard>.jsonl", "scores/index.json", "first_names.jsonl",
                                            "answers.jsonl", "summary_<mode>.csv", "summary_<mode>_by_group.csv", "summary_<mode>_sign.csv",
                                            "cut_off_by_team_size.csv"}
    assert results.summary_by_group_file("score") == "summary_score_by_group.csv" and results.sign_file("answers") == "summary_answers_sign.csv"
    assert "eligible" in results.SUMMARY_COLUMNS and "unknown_z_cell" in results.SUMMARY_COLUMNS and results.GROUP_SUMMARY_COLUMNS[0] == "group"
    assert results.SETTING_KEYS[0] == "setting_id" and "batch_id" in results.SCORE_KEYS and "parse_class" in results.ANSWER_KEYS
    assert results.shard_name(28, "p1_and_generated") == "L28_p1gen" and results.shard_name(None, None) == "baseline"
    assert results.shard_name(3, "all") == "L3_all" and results.STATS_COLUMNS == ("setting_id", "metric", "n", "mean", "effect")


def test_names_come_from_their_owners():
    """Audit DUP-I3, I4: the margins are named by authorship/metrics/margins.py, the first-name and answer
    metrics by the panel (``first_is_any_true``, not a steer-only ``any_true_first``), the positions by
    llm/hooks.py; the re-run columns are the answer's columns with ``_rerun``."""
    from elm.llm.hooks import POSITION_MODES
    assert results.METRICS == {"score": MARGIN_KEYS, "first_name": ("first_is_any_true", "fa1"), "answers": PANEL_METRICS}
    assert set(results.FIRST_NAME_METRICS) <= set(PANEL_METRICS) and "any_true_first" not in results.FIRST_NAME_KEYS
    assert tuple(k for k in results.SCORE_KEYS if k.startswith("margin") or k == "own_margin") == MARGIN_KEYS
    assert tuple(results.POSITION_SHORT) == POSITION_MODES and len(set(results.POSITION_SHORT.values())) == 4
    assert results.RERUN_KEYS == tuple(f"{k}_rerun" for k in ("generated_text", "finish_reason", "n_tokens", *PANEL_KEYS))
    assert set(results.RERUN_KEYS) <= set(results.ANSWER_KEYS) and not any("160" in k for k in results.ANSWER_KEYS)


def test_a_setting_counts_only_against_its_own_controls():
    """Plan v3 section 1.6: a c1 setting's controls are every random direction and c1's shuffled vectors, never
    c2's; a random direction's are the random ones."""
    t = pd.DataFrame({"kind": ["real", "random", "shuffled", "shuffled", "real", "baseline"],
                      "method": ["c1", "none", "c1", "c2", "c2", "none"]})
    assert results.own_controls(t, "c1").tolist() == [False, True, True, False, False, False]
    assert results.own_controls(t, "c2").tolist() == [False, True, False, True, False, False]
    assert results.own_controls(t, "none").tolist() == [False, True, False, False, False, False]


def test_loaders(tmp_dir):
    grid = [{"setting_id": "baseline"}, {"setting_id": "real-c1-mean-L1-a0.1-p1gen-plus", "kind": "real"}]
    (tmp_dir / results.GRID_FILE).write_text(json.dumps(grid), encoding="utf-8")
    rows = [{"paper_id": "a", "setting_id": "baseline", "margin_all": 0.1}]
    results.scores_dir(tmp_dir).mkdir()
    results.shard_file(tmp_dir, "baseline").write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
    pd.DataFrame(columns=list(results.SUMMARY_COLUMNS)).to_csv(tmp_dir / results.summary_file("score"), index=False)
    (tmp_dir / results.KEPT_FILE).write_text(json.dumps({"mode": "score", "settings": grid[1:]}), encoding="utf-8")
    (tmp_dir / "run.json").write_text(json.dumps({"run_id": "x", "settings": {"from_run": "steer/earlier", "vectors_runs": ["vectors/caa/a"],
                                                                            "split_sha256": "abc"}}), encoding="utf-8")
    assert results.load_grid(tmp_dir) == grid and results.load_rows(tmp_dir, "score")["margin_all"].tolist() == [0.1]
    assert results.load_rows(tmp_dir, "score")["paper_id"].tolist() == ["a"]
    assert results.load_answers(tmp_dir).empty and results.load_rows(tmp_dir, "first_name").empty
    assert tuple(results.load_summary(tmp_dir, "score").columns) == results.SUMMARY_COLUMNS
    assert results.load_kept_settings(tmp_dir)["settings"][0]["kind"] == "real" and results.run_mode(tmp_dir) == "score"
    assert results.load_from_run(tmp_dir) == "steer/earlier" and results.load_from_run(tmp_dir / "nowhere") is None
    assert results.load_vectors_runs(tmp_dir) == ["vectors/caa/a"]
    assert results.load_vectors_runs(tmp_dir / "nowhere") == []
    assert results.load_alpha_reference(tmp_dir) is None and results.load_alpha_reference(tmp_dir / "nowhere") is None
    card = json.loads((tmp_dir / "run.json").read_text(encoding="utf-8"))
    card["settings"]["defaults"] = {"alpha_reference": {"method": "c1", "aggregation": "mean"}}
    (tmp_dir / "run.json").write_text(json.dumps(card), encoding="utf-8")
    assert results.load_alpha_reference(tmp_dir) == {"method": "c1", "aggregation": "mean"}      # the evaluate figures' unit (2026-10-27)
    assert results.list_shards(tmp_dir / "nowhere") == [] and results.load_rows(tmp_dir / "nowhere", "score").empty


def test_shards_stream_and_a_torn_tail_is_left_out(tmp_dir, capsys):
    results.scores_dir(tmp_dir).mkdir()
    for shard, pid in (("L1_p1gen", "a"), ("L0_all", "b"), ("baseline", "c")):
        results.shard_file(tmp_dir, shard).write_text(json.dumps({"paper_id": pid, "setting_id": shard}) + "\n", encoding="utf-8")
    assert [p.stem for p in results.list_shards(tmp_dir)] == ["baseline", "L0_all", "L1_p1gen"]           # the baseline first
    assert [r["paper_id"] for r in results.iter_scores(tmp_dir)] == ["c", "b", "a"]
    torn = results.shard_file(tmp_dir, "L1_p1gen")
    clean = torn.read_bytes()
    torn.write_bytes(clean + b'{"paper_id": "z", "setting_id": "L1_p1')
    assert [r["paper_id"] for r in results.iter_scores(tmp_dir)] == ["c", "b", "a"] and torn.read_bytes() != clean   # left out, file untouched
    assert "torn last line" in capsys.readouterr().out
    torn.write_bytes(b'{"paper_id": "a"}\nnot json\n' + clean)
    with pytest.raises(ValueError, match="not valid JSON"):
        list(results.iter_scores(tmp_dir))


def test_score_effects_from_shards(tmp_dir):
    results.scores_dir(tmp_dir).mkdir()
    base = [{"paper_id": p, "setting_id": "baseline", "margin_all": b, "own_margin": None} for p, b in (("a", 0.0), ("b", 1.0), ("c", 2.0))]
    v = [{"paper_id": "a", "setting_id": "v", "margin_all": 0.5, "own_margin": 1.0}, {"paper_id": "b", "setting_id": "v", "margin_all": 2.0, "own_margin": None},
         {"paper_id": "c", "setting_id": "v", "margin_all": None, "own_margin": None}, {"paper_id": "a", "setting_id": "v", "margin_all": 9.0, "own_margin": 9.0},
         {"paper_id": "a", "setting_id": "w", "margin_all": "0.25", "own_margin": None}, {"paper_id": "zz", "setting_id": "w", "margin_all": 7.0, "own_margin": None}]
    results.shard_file(tmp_dir, "baseline").write_text("".join(json.dumps(r) + "\n" for r in base), encoding="utf-8")
    results.shard_file(tmp_dir, "L1_p1gen").write_text("".join(json.dumps(r) + "\n" for r in v), encoding="utf-8")
    t = results.score_effects(tmp_dir, ["margin_all", "own_margin"]).set_index(["setting_id", "metric"])
    assert tuple(t.reset_index().columns) == results.STATS_COLUMNS and len(t) == 6
    assert t.loc[("baseline", "margin_all"), ["n", "mean", "effect"]].tolist() == pytest.approx([3, 1.0, 0.0])
    assert t.loc[("v", "margin_all"), "n"] == 2 and t.loc[("v", "margin_all"), "effect"] == pytest.approx((0.5 + 1.0) / 2)   # the repeat and the None left out
    assert t.loc[("v", "margin_all"), "mean"] == pytest.approx(1.25) and t.loc[("v", "own_margin"), "n"] == 0
    assert math.isnan(t.loc[("v", "own_margin"), "effect"]) and t.loc[("v", "own_margin"), "mean"] == pytest.approx(1.0)
    assert t.loc[("w", "margin_all"), "n"] == 1 and t.loc[("w", "margin_all"), "effect"] == pytest.approx(0.25)   # "zz" has no baseline
    only_a = results.score_effects(tmp_dir, ["margin_all"], paper_ids={"a"}).set_index(["setting_id", "metric"])
    assert only_a.loc[("baseline", "margin_all"), "n"] == 1 and only_a.loc[("v", "margin_all"), "effect"] == pytest.approx(0.5)
    assert results.score_effects(tmp_dir / "nowhere", ["margin_all"]).empty


def test_rank_among_controls_is_nan_for_a_nan_effect():
    """The one rank of the steer summaries and the evaluate tables: 0 = beats every control; NaN controls are
    left out; a NaN effect has no rank (the evaluate copy used to give it the worst rank)."""
    assert results.rank_among_controls(0.5, [0.1, 0.6, 0.5, math.nan], 1) == 2 and results.rank_among_controls(1.0, [0.1, 0.2], 1) == 0
    assert math.isnan(results.rank_among_controls(math.nan, [0.1, 0.2], 1)) and results.rank_among_controls(0.0, [], 1) == 0


def test_rank_among_controls_follows_the_metric_direction():
    """Gemini audit AC-1 (2026-11-30): the CAA test's HR2 fell by 0.0014 (a gain) and was ranked 21 of 21, the
    worst, because every metric was ranked larger-is-better. A metric where smaller is better (HR2, H, U) counts
    the controls whose effect is at most the setting's; n_names, neither better nor worse, has no rank."""
    controls = [-0.0010, 0.0005, -0.0014, math.nan]
    assert results.rank_among_controls(-0.0014, controls, better_sign("hr2")) == 1      # ties count, as for +1
    assert results.rank_among_controls(-0.0020, controls, better_sign("hr2")) == 0      # it lowers HR2 most: the best
    assert results.rank_among_controls(-0.0020, controls, better_sign("m")) == 3        # the old reading: the worst
    assert [better_sign(m) for m in ("h", "u", "hr2", "m", "info", "margin_all", "n_names")] == [-1, -1, -1, 1, 1, 1, 0]
    assert math.isnan(results.rank_among_controls(5.0, [1.0, 2.0], better_sign("n_names")))
    with pytest.raises(ValueError, match="sign"):
        results.rank_among_controls(1.0, [0.5], 2)


def test_the_tables_load_without_torch():
    """The evaluate stage reads a steer run's tables on a laptop without torch (audit STR-S11)."""
    code = "import sys; sys.modules['torch'] = None; import elm.stages.steer.results as r; print(r.SCORE)"
    out = subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": str(SRC)}, capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "score", out.stderr


def test_a_run_with_the_old_group_names_is_read_with_the_new_ones(tmp_dir):
    """A steer run before 2026-10-18 stores the groups target / guard / control and the column control_z_cell (its files
    are never edited): load_summary renames the column to unknown_z_cell, load_summary_by_group and load_cut_offs map
    the group values; a table written with today's names comes back unchanged."""
    pd.DataFrame({"setting_id": ["s"], "metric": ["margin_all"], "control_z_cell": [2.5]}).to_csv(
        tmp_dir / results.summary_file("score"), index=False)
    pd.DataFrame({"group": ["control", "guard", "target"], "setting_id": ["s"] * 3}).to_csv(
        tmp_dir / results.summary_by_group_file("score"), index=False)
    pd.DataFrame({"setting_id": ["s"], "group": ["target"], "n": [1]}).to_csv(tmp_dir / results.CUT_OFF_FILE, index=False)
    assert results.load_summary(tmp_dir, "score")[results.UNKNOWN_Z].tolist() == [2.5]
    assert results.load_summary_by_group(tmp_dir, "score")["group"].tolist() == ["unknown", "recalled", "known"]
    assert results.load_cut_offs(tmp_dir)["group"].tolist() == ["known"]
    assert results.UNKNOWN_Z == "unknown_z_cell" and results.N_KNOWN_PAPERS == "n_known_papers"
    pd.DataFrame({"setting_id": ["s"], "metric": ["margin_all"], "unknown_z_cell": [1.0]}).to_csv(
        tmp_dir / results.summary_file("score"), index=False)
    assert results.load_summary(tmp_dir, "score").columns.tolist() == ["setting_id", "metric", "unknown_z_cell"]


def test_a_compressed_rows_file_is_found(tmp_dir):
    """A complete answers run keeps answers.jsonl.gz only (report.summarize compresses it): run_mode and the row
    loaders find it."""
    import gzip
    with gzip.open(tmp_dir / "answers.jsonl.gz", "wt", encoding="utf-8") as f:
        f.write(json.dumps({"paper_id": "a", "setting_id": "baseline", "finish_reason": "stop"}) + "\n")
    assert results.run_mode(tmp_dir) == "answers" and results.load_answers(tmp_dir)["paper_id"].tolist() == ["a"]
    assert [r["paper_id"] for r in results.iter_rows(tmp_dir, "answers")] == ["a"]
