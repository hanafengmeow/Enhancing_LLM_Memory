"""The label stage end to end on toy runs (elm.stages.label.pipeline): labels under both rules, groups,
incomplete papers, margins, the run folder, the checks, the upstream checks (the runs and the prepared files fit
together), a broken open row, the coauthor mark on a worked example, and the refusal to rewrite a finished run."""

import math

import pandas as pd
import pytest

from elm.common import runs
from elm.stages.label import pipeline
from elm.stages.label.results import BINS_FILE, LABEL_COLUMNS, LABELS_FILE, RULES_FILE, load_labels, load_rules
from elm.stages.label.rules import load_rules as base_rules

BASE_RULES = base_rules()   # the thresholds of config/base.yaml -> label


def test_make_labels_every_paper_and_writes_the_run(toy):
    out = pipeline.make(toy.filter_run, gap_run=toy.gap_run, out_dir=toy.dir / "label_toy", papers=toy.papers)
    df = load_labels(out).set_index("paper_id")
    assert tuple(load_labels(out).columns) == LABEL_COLUMNS and len(df) == 24
    assert df.loc["a01", ["recall_level", "mc_team_outcome", "group"]].tolist() == ["R0", "strong", "known"]
    assert df.loc["a01", ["mc_team_outcome_tight", "group_tight"]].tolist() == ["strong", "known"]
    assert df.loc["b1", ["mc_team_outcome_tight", "group_tight"]].tolist() == ["uncertain", "notsure"]   # a = 3: tight says no
    # incomplete multiple choice (3 orders, 2 orders, no order at all): no outcome, notsure; the R2 paper
    # (d1) stays recalled, since the open answer alone makes a recalled paper
    for pid in ("d2", "d3"):
        assert df.loc[pid, ["mc_team_outcome", "group", "mc_team_outcome_tight", "group_tight"]].tolist() == ["incomplete", "notsure"] * 2
    assert df.loc["d1", ["mc_team_outcome", "group", "mc_team_outcome_tight", "group_tight"]].tolist() == ["incomplete", "recalled"] * 2
    assert df.loc["d1", "recall_level"] == "R2" and df.loc["d1", "mc_team_a"] == 3 and math.isnan(df.loc["d3", "mc_team_p_true"])
    assert df.loc["a02", ["mc_team_a", "mc_team_outcome", "group"]].tolist() == [1, "fail", "unknown"]
    assert df.loc["b1", ["recall_level", "mc_team_a", "mc_team_outcome", "group"]].tolist() == ["R1", 3, "pass", "known"]
    assert df.loc["b2", ["recall_level", "group"]].tolist() == ["R2", "recalled"]
    assert df.loc["b3", ["mc_team_a", "mc_team_consistent_wrong", "group"]].tolist() == [2, False, "notsure"]
    assert df.loc["b4", ["mc_team_a", "mc_team_mass_min", "group"]].tolist() == [2, 0.4, "notsure"]   # the mass rule
    assert df.loc["b6", ["mc_team_consistent_wrong", "group"]].tolist() == [True, "unknown"]
    assert df.loc["c2", "group"] == "known" and df.loc["c3", "group"] == "unknown" and df.loc["c1", "group"] == "recalled"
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
    assert card["status"] == "complete" and card["n_papers"] == 24 and card["model"] == "qwen/qwen3-32b"
    assert card["upstream_runs"] == [str(toy.filter_run.resolve()), str(toy.gap_run.resolve())]
    assert card["settings"]["rules"] == BASE_RULES
    assert card["checks"]["floor"] == {"bin": "0-2", "n": 12, "pass_rate": pytest.approx(1 / 12), "max_pass_rate": 0.1,
                                       "exceeded": False, "pass_rate_tight": pytest.approx(1 / 12), "exceeded_tight": False,
                                       "n_not_recalled": 12, "pass_rate_not_recalled": pytest.approx(1 / 12),
                                       "pass_rate_not_recalled_tight": pytest.approx(1 / 12)}
    assert card["checks"]["known_positive"] == {"n_recalled": 3, "pass_rate": 1.0, "min_pass_rate": 0.9, "passed": True}
    assert card["checks"]["letter_mass"] == {"n_orders": 89, "low_mass_share": pytest.approx(1 / 89), "max_share": 0.1, "passed": True}
    assert card["checks"]["incomplete"] == {"n": 3} and card["checks_passed"] is True
    assert load_rules(out) == BASE_RULES
    for f in (LABELS_FILE, BINS_FILE, RULES_FILE, "run.json", "README.md"):
        assert (out / f).exists()
    assert "recalled" in card["one_line_result"] and "plain labels hold" in card["one_line_result"] and "checks passed" in card["one_line_result"]
    assert set(df.index[df["group"] == "notsure"]) == {"b3", "b4", "d2", "d3"}            # d1 (R2, incomplete) is recalled
    # the counts behind the outcome (LAB-M7): orders read, low-mass orders, completeness, ties, false lists
    assert df.loc["b4", ["mc_n_orders", "mc_n_low_mass", "mc_orders_complete", "mc_team_n_ties"]].tolist() == [4, 1, True, 0]
    assert df.loc["d2", ["mc_n_orders", "mc_orders_complete"]].tolist() == [2, False]
    assert df.loc["a01", "n_false_lists"] == 3 and df.loc["c3", "n_false_lists"] == 0 and df.loc["b2", "n_false_lists"] == 0
    assert card["checks"]["open_answers"] == {"n_papers": 24, "n_labelled": 24, "n_without_open_answer": 0}
    # the prepared files behind the labels (LAB-I2): recorded, and the gap run's lists 0-3 are the team options
    assert {k: card["settings"][k] for k in toy.hashes} == toy.hashes
    assert card["checks"]["candidate_lists"]["n_compared"] == 9108


def test_second_draw_columns_pass_under_both_one_or_neither(toy):
    out = pipeline.make(toy.filter_run, out_dir=toy.dir / "label_b", papers=toy.papers, tag="b")
    df = load_labels(out).set_index("paper_id")
    cols = ["mc_team_b_a", "mc_team_b_p_true", "mc_team_b_outcome", "pass_agree", "strong_both", "group_both"]
    # a01: strong under both -> both, strong_both, known stays; b1: pass, then fail -> one, notsure;
    # c3: fail under both -> neither, unknown stays; b2: a recalled paper is recalled whatever the draws say
    assert df.loc["a01", cols].tolist() == [4, pytest.approx(0.75), "strong", "both", True, "known"]
    assert df.loc["b1", cols].tolist() == [0, pytest.approx(0.1125), "fail", "one", False, "notsure"]
    assert df.loc["c3", cols].tolist() == [0, pytest.approx(0.1125), "fail", "neither", False, "unknown"]
    assert df.loc["b2", ["mc_team_b_outcome", "pass_agree", "group_both", "group"]].tolist() == ["fail", "one", "recalled", "recalled"]
    # b3 (uncertain) and b6 (fail) pass only under the second draw: one, notsure; the first draw's group stays
    assert df.loc["b3", ["mc_team_b_outcome", "pass_agree", "group_both", "group"]].tolist() == ["strong", "one", "notsure", "notsure"]
    assert df.loc["b6", ["mc_team_b_a", "mc_team_b_outcome", "pass_agree", "group_both", "group"]].tolist() == [3, "pass", "one", "notsure", "unknown"]
    # an incomplete second draw (c2) or first draw (d1): no comparison
    assert df.loc["c2", ["mc_team_b_a", "mc_team_b_outcome", "group"]].tolist() == [3, "incomplete", "known"]
    assert df.loc["c2", ["pass_agree", "strong_both", "group_both"]].isna().all()
    assert df.loc["d1", ["mc_team_b_outcome", "mc_team_outcome"]].tolist() == ["strong", "incomplete"]
    assert df.loc["d1", ["pass_agree", "strong_both", "group_both"]].isna().all()
    # papers without a second draw: every column empty; the first-draw labels are untouched
    assert df.loc[["a02", "b4", "b5", "c1", "d2", "d3"], cols].isna().all().all()
    assert df["mc_team_b_a"].notna().sum() == 8 and df["pass_agree"].notna().sum() == 6
    assert tuple(load_labels(out).columns) == LABEL_COLUMNS
    card = runs.read_run_card(out)
    assert card["checks"]["second_draw"] == {"n_second_draw": 8, "n_compared": 6, "n_both": 1, "n_one": 4, "n_neither": 1,
                                             "pass_agree_rate": pytest.approx(2 / 6), "pass_kappa": pytest.approx(-1 / 3),
                                             "strong_both_share": pytest.approx(1 / 6)}
    assert card["checks_passed"] is True                                  # the second draw is reported, not a check
    assert "second draw: pass label agrees 33.3% of 6" in card["one_line_result"]
    assert "Second draw of the false lists for 8 papers (6 compared)" in card["result_sentences"][2]
    assert "kappa -0.33" in card["result_sentences"][2]


def test_make_without_a_gap_run_leaves_the_margins_empty(toy):
    out = pipeline.make(toy.filter_run, out_dir=toy.dir / "label_nogap", papers=toy.papers, tag="x")
    df = load_labels(out)
    assert df[["margin_pos1", "margin_all", "margin_any_first", "own_margin"]].isna().all().all()
    assert runs.read_run_card(out)["upstream_runs"] == [str(toy.filter_run.resolve())]
    assert runs.read_run_card(out)["settings"]["gap_run"] is None


def test_an_exceeded_floor_check_is_recorded_and_relabels_nobody(toy):
    r = {**BASE_RULES, "floor_max_pass_rate": 0.05}            # the toy floor bin passes 8.3%
    out = pipeline.make(toy.filter_run, out_dir=toy.dir / "label_tight", papers=toy.papers, rules=r)
    df = load_labels(out).set_index("paper_id")
    card = runs.read_run_card(out)
    assert card["checks"]["floor"]["exceeded"] is True and card["checks_passed"] is True
    assert df.loc["b1", ["mc_team_outcome", "group"]].tolist() == ["pass", "known"]              # the plain label stays
    assert df.loc["b1", ["mc_team_outcome_tight", "group_tight"]].tolist() == ["uncertain", "notsure"]
    assert df.loc["a01", "group"] == df.loc["a01", "group_tight"] == "known"
    assert card["checks"]["floor"]["exceeded_tight"] is True                      # a01 passes the tightened rule too: 1 of 12
    assert "even the tightened labels exceed it (the split refuses both group columns" in card["one_line_result"]
    assert load_rules(out)["floor_max_pass_rate"] == 0.05 and "rule_applied" not in load_rules(out)


def test_failed_checks_make_checks_passed_false(toy, capsys):
    r = {**BASE_RULES, "known_positive_min_pass_rate": 1.01}   # nobody can reach it
    out = pipeline.make(toy.filter_run, out_dir=toy.dir / "label_failed", papers=toy.papers, rules=r)
    card = runs.read_run_card(out)
    assert card["checks"]["known_positive"]["passed"] is False and card["checks_passed"] is False
    assert card["status"] == "complete" and "WARNING" in capsys.readouterr().out
    r = {**BASE_RULES, "low_mass_max_share": 0.0}              # one low-mass order (b4) is one too many
    out = pipeline.make(toy.filter_run, out_dir=toy.dir / "label_mass", papers=toy.papers, rules=r)
    card = runs.read_run_card(out)
    assert card["checks"]["letter_mass"]["passed"] is False and card["checks_passed"] is False


def test_papers_need_an_open_answer_and_the_others_are_counted(toy):
    papers = pd.concat([toy.papers, pd.DataFrame([{"paper_id": "zz", "citation_bin": "0-2", "field": "biology"}])])
    out = pipeline.make(toy.filter_run, out_dir=toy.dir / "label_extra", papers=papers)
    assert "zz" not in set(load_labels(out)["paper_id"])
    assert runs.read_run_card(out)["checks"]["open_answers"] == {"n_papers": 25, "n_labelled": 24, "n_without_open_answer": 1}
    with pytest.raises(ValueError, match="no paper"):
        pipeline.make(toy.filter_run, out_dir=toy.dir / "label_none", papers=papers.iloc[-1:])


def test_make_checks_the_upstream_runs_and_never_rewrites_a_finished_run(toy, monkeypatch):
    with pytest.raises(runs.UpstreamError, match="does not exist"):
        pipeline.make(toy.dir / "no_such_run", out_dir=toy.dir / "x", papers=toy.papers)
    started = toy.write_run(toy.dir / "filter_started", {}, status="started")
    with pytest.raises(runs.UpstreamError, match="not complete"):
        pipeline.make(started, out_dir=toy.dir / "x", papers=toy.papers)
    other = toy.write_run(toy.dir / "gap_other", {}, model="Qwen/Qwen3-8B")
    with pytest.raises(runs.UpstreamError, match="made with"):
        pipeline.make(toy.filter_run, gap_run=other, out_dir=toy.dir / "x", papers=toy.papers)
    # a finished run under data/runs/ (here toy.dir/runs/ plays it) is refused by runs.check_not_finished, the one rule
    monkeypatch.setattr(runs, "path", lambda key: toy.dir)
    out = pipeline.make(toy.filter_run, out_dir=toy.dir / "runs" / "label" / "2026-10-14_qwen3-32b_done", papers=toy.papers)
    assert runs.read_run_card(out)["status"] == runs.COMPLETE
    with pytest.raises(runs.FinishedRunError, match="never rewritten"):
        pipeline.make(toy.filter_run, out_dir=out, papers=toy.papers)


def test_a_gap_run_without_its_candidate_rows_stops_the_labels(toy):
    empty_gap = toy.write_run(toy.dir / "gap_empty", {},     # e.g. candidate_logp.jsonl too big for git and not copied
                              settings=toy.gap_settings(toy.filter_run))
    with pytest.raises(runs.UpstreamError, match="no candidate rows"):
        pipeline.make(toy.filter_run, gap_run=empty_gap, out_dir=toy.dir / "x", papers=toy.papers)


def test_an_answer_naming_true_authors_without_hr2_stops_the_labels(toy):
    """LAB-M3: b1 names 1 true author but its row lost its HR2: refused, naming the paper (it used to become R2)."""
    import json
    opens = [json.loads(line) for line in (toy.filter_run / "open_results.jsonl").read_text(encoding="utf-8").splitlines()]
    mc = (toy.filter_run / "mc_results.jsonl").read_text(encoding="utf-8").splitlines()
    broken = [{**o, "hr2": None} if o["paper_id"] == "b1" else o for o in opens]
    f = toy.write_run(toy.dir / "filter_nohr2", {"open_results.jsonl": broken, "mc_results.jsonl": [json.loads(x) for x in mc]})
    with pytest.raises(runs.UpstreamError, match="paper b1 of the filter run: the open answer names 1 true authors but its HR2"):
        pipeline.make(f, out_dir=toy.dir / "x", papers=toy.papers)
    assert not (toy.dir / "x").exists()


def test_the_coauthor_mark_on_a_worked_example(toy):
    """The coauthor question asks the true list against three lists that each swap one co-author (plan v3 1.4).
    Here its answers differ from the team kind's: a01 (known, team a = 4) wins 3 of its 4 coauthor orders: pass,
    knows_full_list True (tightened: a = 3 is uncertain, so knows_full_list_tight False); c2 (known) wins 1: fail,
    False; b6 (unknown) wins all 4: an outcome but no mark (only known papers are marked); b1 (known) has no coauthor
    item (a single author, say): no outcome, no mark. The mark never changes a group."""
    import json
    mc = [json.loads(line) for line in (toy.filter_run / "mc_results.jsonl").read_text(encoding="utf-8").splitlines()]
    opens = [json.loads(line) for line in (toy.filter_run / "open_results.jsonl").read_text(encoding="utf-8").splitlines()]
    co = (toy.mc_rows("a01", [0.7, 0.6, 0.8, 0.2], [0.1, 0.2, 0.1, 0.6], kind="coauthor")
          + toy.mc_rows("c2", [0.7, 0.1, 0.1, 0.2], [0.2, 0.6, 0.7, 0.6], kind="coauthor")
          + toy.mc_rows("b6", HIGH_CO, [0.1] * 4, kind="coauthor"))
    filter_co = toy.write_run(toy.dir / "filter_co", {"open_results.jsonl": opens, "mc_results.jsonl": mc + co})
    plain = load_labels(pipeline.make(toy.filter_run, out_dir=toy.dir / "label_plain", papers=toy.papers)).set_index("paper_id")
    out = pipeline.make(filter_co, out_dir=toy.dir / "label_co", papers=toy.papers, tag="co")
    df = load_labels(out).set_index("paper_id")
    cols = ["group", "mc_coauthor_a", "mc_coauthor_outcome", "knows_full_list", "mc_coauthor_outcome_tight", "knows_full_list_tight"]
    assert df.loc["a01", cols].tolist() == ["known", 3, "pass", True, "uncertain", False]
    assert df.loc["c2", cols].tolist() == ["known", 1, "fail", False, "fail", False]
    assert df.loc["b6", cols[:3]].tolist() == ["unknown", 4, "strong"] and pd.isna(df.loc["b6", "knows_full_list"])
    assert df.loc["b1", "group"] == "known" and df.loc["b1", cols[1:]].isna().all()
    assert df["group"].equals(plain["group"]) and df["group_tight"].equals(plain["group_tight"])     # never changes a group
    coauthor = runs.read_run_card(out)["checks"]["coauthor"]
    assert (coauthor["n_coauthor_items"], coauthor["n_known_judged"], coauthor["n_knows_full_list"]) == (3, 2, 1)


def test_the_gap_run_must_come_from_the_same_filter_run(toy):
    """own_margin compares the true first author with the first name of the gap run's filter run: a gap run
    made from another filter run (or one that does not say which) is refused before anything is written."""
    other_filter = toy.write_run(toy.dir / "filter_other", {})
    files = {"candidate_logp.jsonl": [{"paper_id": "a01", "candidate_index": 0, "per_name_logp": [-1.0]}]}
    gap_other = toy.write_run(toy.dir / "gap_other_filter", files, settings={"filter_run": str(other_filter.resolve())})
    with pytest.raises(runs.UpstreamError, match="own_margin would mix two runs"):
        pipeline.make(toy.filter_run, gap_run=gap_other, out_dir=toy.dir / "x", papers=toy.papers)
    gap_unknown = toy.write_run(toy.dir / "gap_unknown", files, settings={"mode": "candidates"})
    with pytest.raises(runs.UpstreamError, match="records no filter run"):
        pipeline.make(toy.filter_run, gap_run=gap_unknown, out_dir=toy.dir / "x", papers=toy.papers)
    assert not (toy.dir / "x").exists()


def test_gap_coverage_is_recorded_and_a_gap_run_covering_no_paper_stops(toy, capsys):
    out = pipeline.make(toy.filter_run, gap_run=toy.gap_run, out_dir=toy.dir / "label_cov", papers=toy.papers)
    card = runs.read_run_card(out)
    assert card["checks"]["gap_coverage"] == {"n_papers": 24, "n_with_candidates": 3, "n_without_candidates": 21,
                                              "share": pytest.approx(3 / 24)}
    assert "21 of 24 papers have no candidate rows" in capsys.readouterr().out
    assert "candidate rows for 3 of the 24 papers (21 without" in card["result_sentences"][0]
    nogap = pipeline.make(toy.filter_run, out_dir=toy.dir / "label_cov_none", papers=toy.papers)
    assert runs.read_run_card(nogap)["checks"]["gap_coverage"] is None
    files = {"candidate_logp.jsonl": [{"paper_id": "zz_not_labelled", "candidate_index": 0, "per_name_logp": [-1.0]}]}
    gap_elsewhere = toy.write_run(toy.dir / "gap_elsewhere", files, settings=toy.gap_settings(toy.filter_run))
    with pytest.raises(runs.UpstreamError, match="none of the 24 labelled papers"):
        pipeline.make(toy.filter_run, gap_run=gap_elsewhere, out_dir=toy.dir / "x", papers=toy.papers)
    assert not (toy.dir / "x").exists()


def test_the_readme_counts_the_incomplete_papers_among_the_notsure_only(toy):
    """3 papers are incomplete (d1, d2, d3) but d1 is R2, so a recalled paper: of the 4 notsure (b3, b4, d2, d3), 2 lack a
    complete multiple choice."""
    out = pipeline.make(toy.filter_run, out_dir=toy.dir / "label_excl", papers=toy.papers)
    card = runs.read_run_card(out)
    assert card["checks"]["incomplete"] == {"n": 3}
    assert "4 are notsure (2 of them without a complete multiple choice)" in card["result_sentences"][0]
    assert "4 are notsure (2 of them" in (out / "README.md").read_text(encoding="utf-8")


def test_the_letter_mass_of_the_team_b_and_coauthor_orders_is_reported_only(toy):
    import json
    mc = [json.loads(line) for line in (toy.filter_run / "mc_results.jsonl").read_text(encoding="utf-8").splitlines()]
    opens = [json.loads(line) for line in (toy.filter_run / "open_results.jsonl").read_text(encoding="utf-8").splitlines()]
    # coauthor orders for a01 and b1: the letter mass of 3 of their 8 orders is below letter_mass_min (0.5)
    co = toy.mc_rows("a01", HIGH_CO, [0.1] * 4, mass=[0.3, 0.3, 0.9, 0.9], kind="coauthor")
    co += toy.mc_rows("b1", HIGH_CO, [0.1] * 4, mass=[0.2, 0.9, 0.9, 0.9], kind="coauthor")
    filter_mass = toy.write_run(toy.dir / "filter_mass", {"open_results.jsonl": opens, "mc_results.jsonl": mc + co})
    out = pipeline.make(filter_mass, out_dir=toy.dir / "label_mass_other", papers=toy.papers)
    card = runs.read_run_card(out)
    other = card["checks"]["letter_mass_other_kinds"]
    assert other["team_b"] == {"n_orders": 31, "low_mass_share": 0.0, "max_share": 0.1, "over_max": False}   # the toy's 8 papers
    assert other["coauthor"] == {"n_orders": 8, "low_mass_share": pytest.approx(3 / 8), "max_share": 0.1, "over_max": True}
    assert card["checks_passed"] is True                    # reported only: the team kind's checks decide
    assert "coauthor orders: 37.5% of 8 below the letter mass (ABOVE the maximum; reported only)" in card["result_sentences"][2]


HIGH_CO = [0.7, 0.6, 0.8, 0.9]


def test_the_runs_must_fit_the_prepared_files_they_used(toy):
    """LAB-I2: the papers file, the team items and the candidate lists the runs recorded must be the files of
    data/prepared/ (by sha256), else the labels would join a run's rows with other files: a filter run of another
    papers file, a gap run of another candidates file or of another papers file, and a filter run that asked other
    team items are each refused before anything is written."""
    import shutil
    other = "0" * 64
    cases = [(toy.filter_settings(papers_sha256=other), None, "settings.papers_sha256"),
             (toy.filter_settings(items_sha256={"team": other}), {}, r"settings.items_sha256.team"),
             (None, {"candidates_sha256": other}, "settings.candidates_sha256"),
             (None, {"papers_sha256": other}, "settings.papers_sha256")]
    for i, (flt, gap, msg) in enumerate(cases):
        f = toy.dir / f"filter_{i}"
        shutil.copytree(toy.filter_run, f)
        if flt is not None:
            toy.write_run(f, {}, settings=flt)
        g = None
        if gap is not None:
            g = toy.dir / f"gap_{i}"
            shutil.copytree(toy.gap_run, g)
            toy.write_run(g, {}, settings=toy.gap_settings(f, **gap))
        with pytest.raises(runs.UpstreamError, match=msg):
            pipeline.make(f, gap_run=g, out_dir=toy.dir / "x", papers=toy.papers)
    no_hash = toy.write_run(toy.dir / "filter_nohash", {}, settings={"mode": "measure"})
    with pytest.raises(runs.UpstreamError, match="records settings.papers_sha256 = None"):
        pipeline.make(no_hash, out_dir=toy.dir / "x", papers=toy.papers)
    assert not (toy.dir / "x").exists()
