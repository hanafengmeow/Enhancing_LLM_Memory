"""The label stage end to end on toy runs (elm.stages.label.pipeline): labels, groups, margins, the
run folder, the upstream checks and the refusal to rewrite a finished run."""

import math

import pandas as pd
import pytest

from elm.common import runs
from elm.stages.label import pipeline
from elm.stages.label.results import (BINS_FILE, LABEL_COLUMNS, LABELS_FILE, RULES_FILE, load_labels, load_rules,
                                      papers_in_groups)
from elm.stages.label.rules import DEFAULT_RULES


def test_make_labels_every_paper_and_writes_the_run(toy):
    out = pipeline.make(toy.filter_run, gap_run=toy.gap_run, out_dir=toy.dir / "label_toy", papers=toy.papers)
    df = load_labels(out).set_index("paper_id")
    assert tuple(load_labels(out).columns) == LABEL_COLUMNS and len(df) == 21
    assert df.loc["a01", ["recall_level", "mc_team_outcome", "group"]].tolist() == ["R0", "strong", "target"]
    assert df.loc["a02", ["mc_team_a", "mc_team_outcome", "group"]].tolist() == [1, "fail", "control"]
    assert df.loc["b1", ["recall_level", "mc_team_a", "mc_team_outcome", "group"]].tolist() == ["R1", 3, "pass", "target"]
    assert df.loc["b2", ["recall_level", "group"]].tolist() == ["R2", "guard"]
    assert df.loc["b3", ["mc_team_a", "mc_team_consistent_wrong", "group"]].tolist() == [2, False, "excluded"]
    assert df.loc["b4", ["mc_team_a", "mc_team_mass_min", "group"]].tolist() == [2, 0.4, "excluded"]   # the mass rule
    assert df.loc["b6", ["mc_team_consistent_wrong", "group"]].tolist() == [True, "control"]
    assert df.loc["c2", "group"] == "target" and df.loc["c3", "group"] == "control" and df.loc["c1", "group"] == "guard"
    # the open answer's scores and the first-name flags
    assert df.loc["b1", ["m", "h", "u", "fa1", "first_is_any_true"]].tolist() == [1, 2, 4, 1, 1]
    assert df.loc["a01", "first_is_any_true"] == 0 and math.isnan(df.loc["b2", "first_is_any_true"])
    # the margins: computed for a01 and b1, NaN for c3 (no false teams) and for papers absent from the gap run
    assert df.loc["a01", ["margin_pos1", "margin_any_first", "own_margin"]].tolist() == pytest.approx([3.0, 3.2, -0.5])
    assert df.loc["a01", "margin_all"] == pytest.approx(4 / 3)
    assert df.loc["b1", "margin_pos1"] == pytest.approx(1.0) and math.isnan(df.loc["b1", "own_margin"])
    assert df.loc[["c3", "b2"], "margin_all"].isna().all()
    # the run folder
    card = runs.read_run_card(out)
    assert card["status"] == "complete" and card["n_papers"] == 21 and card["model"] == "qwen/qwen3-32b"
    assert card["upstream_runs"] == [str(toy.filter_run.resolve()), str(toy.gap_run.resolve())]
    assert card["settings"]["rules"] == DEFAULT_RULES
    assert card["checks"]["floor"] == {"bin": "0-2", "n": 12, "pass_rate": pytest.approx(1 / 12), "max_pass_rate": 0.1,
                                       "tightened": False, "rule_applied": "plain"}
    assert card["checks"]["known_positive"] == {"n_guard": 3, "pass_rate": 1.0, "min_pass_rate": 0.9, "passed": True}
    assert load_rules(out) == {**DEFAULT_RULES, "rule_applied": "plain"}
    for f in (LABELS_FILE, BINS_FILE, RULES_FILE, "run.json", "README.md"):
        assert (out / f).exists()
    assert "guard" in card["one_line_result"] and "plain rule" in card["one_line_result"]
    assert set(papers_in_groups(out)["group"]) == {"guard", "target", "control"}
    assert set(papers_in_groups(out, ["excluded"])["paper_id"]) == {"b3", "b4"}


def test_make_without_a_gap_run_leaves_the_margins_empty(toy):
    out = pipeline.make(toy.filter_run, out_dir=toy.dir / "label_nogap", papers=toy.papers, tag="x")
    df = load_labels(out)
    assert df[["margin_pos1", "margin_all", "margin_any_first", "own_margin"]].isna().all().all()
    assert runs.read_run_card(out)["upstream_runs"] == [str(toy.filter_run.resolve())]
    assert runs.read_run_card(out)["settings"]["gap_run"] is None


def test_the_tightened_rule_is_applied_when_the_floor_bin_passes_too_often(toy):
    r = {**DEFAULT_RULES, "floor_max_pass_rate": 0.05}            # the toy floor bin passes 8.3%
    out = pipeline.make(toy.filter_run, out_dir=toy.dir / "label_tight", papers=toy.papers, rules=r)
    df = load_labels(out).set_index("paper_id")
    assert runs.read_run_card(out)["checks"]["floor"]["tightened"] is True
    assert df.loc["b1", ["mc_team_outcome", "group"]].tolist() == ["uncertain", "excluded"]   # a = 3 no longer passes
    assert df.loc["a01", "group"] == "target" and df.loc["c2", "group"] == "target"
    assert load_rules(out)["rule_applied"] == "tightened" and load_rules(out)["floor_max_pass_rate"] == 0.05


def test_papers_need_an_open_answer_and_a_multiple_choice(toy):
    papers = pd.concat([toy.papers, pd.DataFrame([{"paper_id": "zz", "citation_bin": "0-2", "field": "biology"}])])
    out = pipeline.make(toy.filter_run, out_dir=toy.dir / "label_extra", papers=papers)
    assert "zz" not in set(load_labels(out)["paper_id"])
    with pytest.raises(ValueError, match="no paper"):
        pipeline.make(toy.filter_run, out_dir=toy.dir / "label_none", papers=papers.iloc[-1:])


def test_make_checks_the_upstream_runs_and_never_rewrites_a_finished_run(toy):
    with pytest.raises(runs.UpstreamError, match="does not exist"):
        pipeline.make(toy.dir / "no_such_run", out_dir=toy.dir / "x", papers=toy.papers)
    started = toy.write_run(toy.dir / "filter_started", {}, status="started")
    with pytest.raises(runs.UpstreamError, match="not complete"):
        pipeline.make(started, out_dir=toy.dir / "x", papers=toy.papers)
    other = toy.write_run(toy.dir / "gap_other", {}, model="Qwen/Qwen3-8B")
    with pytest.raises(runs.UpstreamError, match="made with"):
        pipeline.make(toy.filter_run, gap_run=other, out_dir=toy.dir / "x", papers=toy.papers)
    out = pipeline.make(toy.filter_run, out_dir=toy.dir / "label_done", papers=toy.papers)
    with pytest.raises(runs.RunConfigError, match="never rewritten"):
        pipeline.make(toy.filter_run, out_dir=out, papers=toy.papers)


def test_first_is_any_true_from_the_row_or_from_the_names():
    assert pipeline.first_is_any_true({"first_is_any_true": 1}) == 1
    assert pipeline.first_is_any_true({"first_is_any_true": 0.0, "names": ["A"], "hallucinated": []}) == 0
    assert pipeline.first_is_any_true({"names": ["A. One", "B. Two"], "hallucinated": ["B. Two"]}) == 1
    assert pipeline.first_is_any_true({"names": ["A. One"], "hallucinated": ["A. One"]}) == 0
    assert pipeline.first_is_any_true({"names": [], "hallucinated": []}) == 0
    assert math.isnan(pipeline.first_is_any_true({"first_is_any_true": None})) and math.isnan(pipeline.first_is_any_true({}))
