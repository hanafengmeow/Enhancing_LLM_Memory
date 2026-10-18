"""What a label run leaves (elm.stages.label.results): its columns and values, and the loaders of the filter files
as tables (the gap file is read by the gap stage's own loader, imported from its owner, never re-exported)."""

import json

import pytest

from elm.common.runs import UpstreamError
from elm.stages.filter.results import MC_FILE, OPEN_FILE
from elm.stages.label import results
from elm.stages.prepare.results import KIND_TEAM_B


def test_upstream_loaders(toy):
    opens = results.load_open_rows(toy.filter_run)
    assert len(opens) == 24 and opens["paper_id"].is_unique and {"m", "hr2", "fa1"} <= set(opens.columns)
    mc = results.load_mc_rows(toy.filter_run)
    assert len(mc) == 21 * 4 + 3 + 2 and set(mc["kind"]) == {"team"}
    mc_b = results.load_mc_rows(toy.filter_run, kind=KIND_TEAM_B)
    assert len(mc_b) == 7 * 4 + 3 and set(mc_b["kind"]) == {"team_b"} and mc_b["paper_id"].nunique() == 8
    assert results.load_mc_rows(toy.filter_run, kind="coauthor").empty
    for name in ("load_candidate_logp", "CANDIDATE_LOGP_FILE", "N_FALSE_CANDIDATES", "MC_KIND_TEAM_B", "papers_in_groups"):
        assert not hasattr(results, name), name                          # DUP-M1, LAB-M9: no re-exports, no dead loader


def test_a_repeated_open_row_keeps_its_last_row_a_repeated_order_is_refused(toy):
    """A paper's open row written twice: the last one counts (the measure report keeps such a run partial). An
    order written twice (same paper, kind and order_index) is refused, whichever kind is read: no row can be
    preferred (it used to make the paper incomplete here and kept the last row in the measure report)."""
    rows = [{"paper_id": "p", "m": 0}, {"paper_id": "p", "m": 2}]
    mcs = [{"paper_id": "p", "kind": "team", "order_index": 0, "probs": None}]
    run = toy.write_run(toy.dir / "dup", {OPEN_FILE: rows, MC_FILE: mcs})
    assert results.load_open_rows(run)["m"].tolist() == [2]
    assert len(results.load_mc_rows(run)) == 1
    twice = toy.mc_rows("p", [0.9] * 4, [0.05] * 4) + toy.mc_rows("q", [0.9] * 4, [0.05] * 4, kind="coauthor")[1:2] * 2
    run = toy.write_run(toy.dir / "dup_order", {OPEN_FILE: rows, MC_FILE: twice})
    for kind in ("team", "coauthor"):
        with pytest.raises(UpstreamError, match=r"dup_order: 1 rows .* repeat an order already written.*'q', 'coauthor', 1"):
            results.load_mc_rows(run, kind=kind)
    assert results.load_open_rows(toy.dir / "missing").empty
    assert results.load_mc_rows(toy.dir / "missing").empty


def test_multiple_choice_rows_without_a_kind_are_refused_never_taken_as_team(toy):
    good = toy.mc_rows("p", [0.9] * 4, [0.05] * 4)
    # the 10/5 runs: rows of the old modes carry "mode" and a shuffle, no kind -> old format, not usable
    old = [{"paper_id": "p", "mode": "random_field", "shuffle": 0, "order": [0, 1, 2, 3], "correct_label": "A"}]
    run = toy.write_run(toy.dir / "old_format", {MC_FILE: old + good})
    with pytest.raises(UpstreamError, match="old-format multiple choice.*not usable for labels") as e:
        results.load_mc_rows(run)
    assert "old_format" in str(e.value)                                     # names the run
    # a row with neither kind nor mode: refused with the run's name and the count
    bad = [{"paper_id": "p", "order_index": 0, "probs": None}]
    run = toy.write_run(toy.dir / "no_kind", {MC_FILE: good + bad})
    with pytest.raises(UpstreamError, match="no_kind.*1 of 5 rows.*have no 'kind'"):
        results.load_mc_rows(run)
    assert results.load_mc_rows(toy.write_run(toy.dir / "fine", {MC_FILE: good}))["kind"].tolist() == ["team"] * 4


def test_written_columns_and_constants():
    assert set(results.WRITTEN_COLUMNS) == {results.LABELS_FILE, results.BINS_FILE}
    assert results.PASSING == ("strong", "pass") and set(results.PASSING) <= set(results.OUTCOMES)
    assert results.OUTCOMES == ("strong", "pass", "uncertain", "fail", "incomplete") and results.RULED == results.OUTCOMES[:4]
    assert results.GROUPS == ("recalled", "known", "unknown", "notsure") and results.RECALL_LEVELS == (results.R0, results.R1, results.R2)
    i = results.LABEL_COLUMNS.index("mc_team_mass_min")                  # LAB-M7: the counts behind the outcome are written
    assert results.LABEL_COLUMNS[i + 1:i + 6] == (*results.MC_COUNT_COLUMNS, "mc_team_outcome")
    assert results.MARGIN_COLUMNS == ("margin_pos1", "margin_all", "margin_any_first", "own_margin", "n_false_lists")
    assert results.LABEL_COLUMNS[-14:-12] == ("mc_team_outcome_tight", "group_tight")
    assert results.LABEL_COLUMNS[-12:-6] == results.SECOND_DRAW_COLUMNS == (
        "mc_team_b_a", "mc_team_b_p_true", "mc_team_b_outcome", "pass_agree", "strong_both", "group_both")
    assert results.LABEL_COLUMNS[-6:] == results.COAUTHOR_COLUMNS == (
        "mc_coauthor_a", "mc_coauthor_p_true", "mc_coauthor_outcome", "knows_full_list",
        "mc_coauthor_outcome_tight", "knows_full_list_tight")
    assert {"n_incomplete", "n_strong_tight", "n_notsure_tight", "pass_rate_tight", "recalled_pass_rate_tight"} <= set(results.BIN_COLUMNS)
    assert results.BIN_COLUMNS[-10:-6] == results.SECOND_DRAW_BIN_COLUMNS == ("n_second_draw", "pass_agree_rate", "pass_kappa", "strong_both_share")
    assert results.BIN_COLUMNS[-6:] == results.COAUTHOR_BIN_COLUMNS
    assert results.PASS_AGREE == ("both", "one", "neither")
    assert json.dumps(results.RECALL_LEVELS) == '["R0", "R1", "R2"]'


def test_the_label_rules_for_a_reader_that_writes_no_run():
    """The analysis stage reads the label rules through these, never a copy: the recall level of each answer, the
    labels of a filter run's rows (no gap run: the margins stay NaN), and the agreement of the two draws."""
    import math

    import pandas as pd

    from elm.stages.label.results import label_papers, pass_agreement, recall_levels

    from .conftest import mc_rows, open_row, toy_papers
    assert recall_levels([0, 1, 2, float("nan")], [1.0, 0.8, 0.2, float("nan")]) == ["R0", "R1", "R2", "R0"]
    with pytest.raises(ValueError, match="HR2"):
        recall_levels([1], [float("nan")])
    opens = pd.DataFrame([open_row("b1", 1, 2, 4), open_row("c2", 0, 2, 2)])
    team = pd.DataFrame(mc_rows("b1", [0.7, 0.6, 0.3, 0.9], [0.2, 0.3, 0.5, 0.05]) + mc_rows("c2", [0.7] * 4, [0.1] * 4))
    team_b = pd.DataFrame(mc_rows("b1", [0.1] * 4, [0.6] * 4, kind="team_b"))
    df, checks = label_papers(opens, team, toy_papers(), team_b)
    lab = df.set_index("paper_id")
    assert (lab.loc["b1", "mc_team_a"], lab.loc["b1", "mc_team_outcome"], lab.loc["b1", "group"]) == (3, "pass", "known")
    assert lab.loc["c2", "mc_team_outcome"] == "strong" and math.isnan(lab.loc["b1", "margin_all"])
    assert lab.loc["b1", "pass_agree"] == "one" and "floor" in checks
    agree = pass_agreement(df)
    assert (agree["n_second_draw"], agree["n_compared"], agree["n_one"]) == (1, 1, 1)


def test_a_run_with_the_old_group_names_is_read_with_the_new_ones(tmp_path):
    """The groups were renamed on 2026-10-18 (user): guard -> recalled, target -> known, control -> unknown,
    excluded -> notsure. A finished run keeps the old names in its files (never edited); the loaders map them once
    (OLD_GROUP_NAMES), the values of group / group_tight / group_both and the column names of bin_table.csv. A file
    written with today's names comes back unchanged; a part name such as ``build`` or NaN is never touched."""
    import pandas as pd

    assert results.OLD_GROUP_NAMES == {"guard": "recalled", "target": "known", "control": "unknown", "excluded": "notsure"}
    assert set(results.OLD_GROUP_NAMES.values()) == set(results.GROUPS)
    assert [results.new_group_name(x) for x in ("target", "known", "build", None)] == ["known", "known", "build", None]
    assert results.new_group_keys({"target": 40, "control": 20, "guard": 10}) == {"known": 40, "unknown": 20, "recalled": 10}
    assert results.new_group_keys(["target", "unknown"]) == ["known", "unknown"]
    with pytest.raises(ValueError, match="names one group twice"):
        results.new_group_keys({"target": 40, "known": 10})
    assert results.old_column_names(["n_known", "recalled_pass_rate_tight", "n_strong", "knows_full_list"]) == {
        "n_target": "n_known", "n_targets": "n_known", "guard_pass_rate_tight": "recalled_pass_rate_tight",
        "guards_pass_rate_tight": "recalled_pass_rate_tight"}
    assert results.with_new_group_keys({"n_states_controls": 200, "n_shuffled": 2}, ["n_states_unknown", "n_shuffled"]) == {
        "n_states_unknown": 200, "n_shuffled": 2}
    assert results.with_new_group_keys(None, ["n_states_unknown"]) == {}
    with pytest.raises(ValueError, match="names one setting twice"):
        results.with_new_group_keys({"n_states_controls": 200, "n_states_unknown": 5}, ["n_states_unknown"])
    stored = {"step": "steer", "papers": {"parts": ["tune"], "groups": {"target": 40, "guard": 10}}, "n_states_controls": 200}
    assert results.with_new_group_settings(stored, ["n_states_unknown"]) == {
        "step": "steer", "papers": {"parts": ["tune"], "groups": {"known": 40, "recalled": 10}}, "n_states_unknown": 200}
    assert results.with_new_group_settings({"papers": {"parts": ["tune"]}}) == {"papers": {"parts": ["tune"]}}
    with pytest.raises(ValueError, match="come twice"):
        results.with_new_group_names(pd.DataFrame({"n_target": [1], "n_known": [2]}), ["n_known"])
    run = tmp_path / "old_run"
    run.mkdir()
    pd.DataFrame({"paper_id": ["1", "2", "3", "4"], "group": ["guard", "target", "control", "excluded"],
                  "group_tight": ["guard", "excluded", "control", "excluded"],
                  "group_both": ["guard", "target", None, "excluded"]}).to_csv(run / results.LABELS_FILE, index=False)
    lab = results.load_labels(run)
    assert lab["group"].tolist() == ["recalled", "known", "unknown", "notsure"]
    assert lab["group_tight"].tolist() == ["recalled", "notsure", "unknown", "notsure"]
    assert lab["group_both"].tolist()[:2] == ["recalled", "known"] and pd.isna(lab["group_both"][2])
    pd.DataFrame({"bin": ["all"], "n_guard": [1], "n_target": [2], "n_control_tight": [3], "guard_pass_rate": [0.5],
                  "n_strong": [4]}).to_csv(run / results.BINS_FILE, index=False)
    assert results.load_bin_table(run).columns.tolist() == ["bin", "n_recalled", "n_known", "n_unknown_tight",
                                                            "recalled_pass_rate", "n_strong"]
    new = tmp_path / "new_run"
    new.mkdir()
    lab.to_csv(new / results.LABELS_FILE, index=False)
    assert results.load_labels(new).equals(lab)


def test_a_rules_file_with_the_old_threshold_name_is_read_with_the_new_one(tmp_dir):
    """The recalled-pass check was called known-positive before 2026-10-18: a finished run's rules.yaml keeps
    ``known_positive_min_pass_rate`` (never edited) and load_rules returns it as ``recalled_min_pass_rate``."""
    from elm.stages.label.results import RULES_FILE, load_rules
    (tmp_dir / RULES_FILE).write_text("known_positive_min_pass_rate: 0.9\npass_min_orders: 3\n", encoding="utf-8")
    assert load_rules(tmp_dir) == {"recalled_min_pass_rate": 0.9, "pass_min_orders": 3}
