"""The label run summary (elm.stages.label.report): the per-bin table, the card and the README."""

import math

import pandas as pd
import pytest

from elm.common import runs
from elm.stages.label import pipeline, report
from elm.stages.label.results import BIN_COLUMNS, BINS_FILE, LABEL_COLUMNS, load_bin_table
from elm.stages.label.rules import apply_rules, load_rules

BASE_RULES = load_rules()   # the thresholds of config/base.yaml -> label


def _labelled(toy, second_draw=True):
    from elm.stages.gap.results import load_candidate_logp
    from elm.stages.label.results import load_mc_rows, load_open_rows
    from elm.stages.prepare.results import KIND_TEAM_B
    return pipeline.build_labels(load_open_rows(toy.filter_run), load_mc_rows(toy.filter_run), toy.papers,
                                 load_candidate_logp(toy.gap_run), BASE_RULES,
                                 mc_rows_b=load_mc_rows(toy.filter_run, KIND_TEAM_B) if second_draw else None)


def test_bin_table_counts_per_level_outcome_and_group(toy):
    df, checks = _labelled(toy)
    table = report.bin_table(df)
    assert (table.index.name, *table.columns) == BIN_COLUMNS
    assert list(table.index) == ["0-2", "3-4", "257-512", "4097+", "all"]       # config bin order
    b = table.loc["257-512"]
    assert b[["n", "n_R0", "n_R1", "n_R2"]].tolist() == [6, 2, 2, 2]
    assert b[["n_strong", "n_pass", "n_uncertain", "n_fail", "n_incomplete"]].tolist() == [2, 1, 2, 1, 0]
    assert b[["n_recalled", "n_known", "n_unknown", "n_notsure"]].tolist() == [2, 1, 1, 2]
    assert b["pass_rate"] == pytest.approx(0.5) and b["recalled_pass_rate"] == 1.0 and b["low_mass_share"] == pytest.approx(1 / 24)
    # the same bin under the tightened rule: b1 (a = 3) is uncertain and notsure; the recalled papers stay
    assert b[["n_strong_tight", "n_pass_tight", "n_uncertain_tight", "n_fail_tight"]].tolist() == [2, 0, 3, 1]
    assert b[["n_recalled_tight", "n_known_tight", "n_unknown_tight", "n_notsure_tight"]].tolist() == [2, 0, 1, 3]
    assert b["pass_rate_tight"] == pytest.approx(2 / 6) and b["recalled_pass_rate_tight"] == 1.0
    assert table.loc["0-2", "pass_rate"] == pytest.approx(1 / 12) and math.isnan(table.loc["0-2", "recalled_pass_rate"])
    # the incomplete papers: counted, out of the rates, notsure under both rules unless recalled (d1 is R2: recalled)
    d = table.loc["3-4"]
    assert d[["n", "n_incomplete", "n_notsure", "n_notsure_tight", "n_R2", "n_recalled"]].tolist() == [3, 3, 2, 2, 1, 1]
    assert math.isnan(d["pass_rate"]) and math.isnan(d["recalled_pass_rate"]) and math.isnan(d["pass_rate_tight"])
    assert table.loc["all", "n"] == 24 and table.loc["all", "n_recalled"] == 4 and table.loc["all", "n_incomplete"] == 3
    assert table.loc["all", "pass_rate"] == pytest.approx((table.loc["all", "n_strong"] + table.loc["all", "n_pass"]) / 21)
    # the second draw per bin: 0-2 has a01 (agrees, both constant -> no kappa); 257-512 has b1, b2, b3, b6, all
    # disagreeing (kappa -1); 4097+ has c2 (incomplete, not compared) and c3; 3-4 has d1 (not compared)
    sd = ["n_second_draw", "pass_agree_rate", "pass_kappa", "strong_both_share"]
    assert table.loc["0-2", sd].tolist()[:2] == [1, 1.0] and math.isnan(table.loc["0-2", "pass_kappa"]) and table.loc["0-2", "strong_both_share"] == 1.0
    assert table.loc["257-512", sd].tolist() == [4, 0.0, -1.0, 0.0]
    assert table.loc["4097+", sd].tolist()[:2] == [2, 1.0] and math.isnan(table.loc["4097+", "pass_kappa"]) and table.loc["4097+", "strong_both_share"] == 0.0
    assert table.loc["3-4", "n_second_draw"] == 1 and table.loc["3-4", sd[1:]].isna().all()
    assert table.loc["all", sd].tolist() == [8, pytest.approx(2 / 6), pytest.approx(-1 / 3), pytest.approx(1 / 6)]
    # without team_b rows the four columns are there and empty (n_second_draw 0)
    df0, _ = _labelled(toy, second_draw=False)
    t0 = report.bin_table(df0)
    assert (t0.index.name, *t0.columns) == BIN_COLUMNS and (t0["n_second_draw"] == 0).all() and t0[sd[1:]].isna().all().all()


def test_the_floor_verdict_says_what_the_split_will_do():
    floor = {"exceeded": False, "exceeded_tight": False}
    assert report.floor_verdict(floor) == "the plain labels hold"
    assert "refuses --group-column group unless" in report.floor_verdict({**floor, "exceeded": True})
    assert "refuses both group columns" in report.floor_verdict({"exceeded": True, "exceeded_tight": True})
    assert "not checked" in report.floor_verdict({"exceeded": None, "exceeded_tight": None})


def test_write_report_writes_table_rules_card_and_readme(toy):
    df, checks = _labelled(toy)
    out = toy.dir / "rep"
    out.mkdir()
    card = report.write_report(out, df, checks, BASE_RULES, model="m", upstream_runs=["filter/x"], settings={"a": 1})
    assert card["status"] == "complete" and card["checks"] == checks and card["upstream_runs"] == ["filter/x"]
    assert card["checks_passed"] is True and report.checks_passed(checks) is True
    assert len(card["result_sentences"]) == 3 and card["result_sentences"][2].count("check passed") == 2
    assert "checks_passed = true" in card["result_sentences"][2] and "both labels are written" in card["result_sentences"][1]
    written = load_bin_table(out)
    assert tuple(written.columns) == BIN_COLUMNS and (out / BINS_FILE).exists()
    text = (out / "README.md").read_text(encoding="utf-8")
    assert "## Result in 3 sentences" in text and "## Per-bin table" in text
    for col in LABEL_COLUMNS:                                   # every written column is explained
        assert f"`{col}`" in text, col
    for col in BIN_COLUMNS:
        assert f"`{col}`" in text, col


def test_a_failed_known_positive_check_is_reported_with_a_warning(toy, capsys):
    df, checks = _labelled(toy)
    df.loc[df["recall_level"] == "R2", "mc_team_a"] = 0
    df, checks = apply_rules(df.drop(columns=["mc_team_outcome", "group", "mc_team_outcome_tight", "group_tight"]), BASE_RULES)
    out = toy.dir / "rep_fail"
    out.mkdir()
    card = report.write_report(out, df, checks, BASE_RULES, model="m", upstream_runs=[], settings={})
    assert checks["known_positive"]["passed"] is False and "CHECK FAILED" in card["result_sentences"][2]
    assert card["checks_passed"] is False and report.checks_passed(checks) is False
    assert "WARNING" in capsys.readouterr().out and runs.read_run_card(out)["status"] == "complete"
    assert isinstance(pd.read_csv(out / BINS_FILE), pd.DataFrame)
    # a check that could not run (no recalled papers) does not count as passed
    assert report.checks_passed({**checks, "known_positive": {**checks["known_positive"], "passed": None}}) is False
