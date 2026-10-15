"""The entries read from the open answers (stages/analysis/open_answers.py), each on its worked example: a near miss
("J. Smith" for "A. Smith"), a refusal, a cut answer, a default made-up name, the second author written first, the
noise re-run, the compare run; and the skips of a missing input."""

import math

import pandas as pd
import pytest

from elm.stages.analysis import open_answers as oa
from elm.stages.analysis.inputs import COMPARE, NOISE, OPEN, SkipEntry
from elm.stages.analysis.results import ALL, OTHER, POSITIONS, entry_file


def _row(table, value, column="bin"):
    return table[table[column] == value].iloc[0]


def test_a1_shares_and_levels_per_bin(toy_inputs):
    t = oa.a1(toy_inputs).tables[entry_file("A1")]
    assert list(t["bin"]) == ["0-2", "3-4", "4097+", ALL]          # base.yaml bin order, then all
    low = _row(t, "0-2")      # p_near R1 (M 1), p_refuse R0, p_dflt1 R0
    assert low["n"] == 3 and low["named_share"] == pytest.approx(1 / 3)
    assert (low["r0_share"], low["r1_share"], low["r2_share"]) == pytest.approx((2 / 3, 1 / 3, 0))
    assert _row(t, "4097+")["r2_share"] == 0.5                       # p_r2 names all three
    assert _row(t, ALL)["n"] == 8


def test_a1_examples_show_each_level(toy_inputs):
    r = oa.a1(toy_inputs)
    levels = {toy_inputs.open.set_index("paper_id").loc[p, "recall_level"] for p in r.examples}
    assert levels == {"R0", "R1", "R2"} and len(r.examples) == 3


def test_a2_same_level_same_text_and_transitions(toy_inputs):
    r = oa.a2(toy_inputs)
    t = r.tables[entry_file("A2")]
    a = _row(t, ALL)
    # p_near: the same text up to surrounding spaces, the same level; p_refuse: named all three then (R2), refuses now (R0)
    assert a["n"] == 2 and a["same_level_share"] == 0.5 and a["identical_text_share"] == 0.5
    assert a["n_R2_R0"] == 1 and a["n_R1_R1"] == 1 and a["n_R0_R2"] == 0
    assert r.examples == ["p_refuse"] and "R2 in the compare run" in r.notes["p_refuse"][0]


def test_a2_transitions_sum_to_the_papers_of_both_runs(toy_inputs):
    t = oa.a2(toy_inputs).tables[entry_file("A2")]
    cells = [c for c in t.columns if c.startswith("n_R")]
    assert len(cells) == 9 and (t[cells].sum(axis=1) == t["n"]).all()
    assert t[t["bin"] != ALL]["n"].sum() == _row(t, ALL)["n"]


def test_a2_is_skipped_without_a_compare_run(toy_inputs):
    toy_inputs.missing[COMPARE] = "no compare_run named"
    with pytest.raises(SkipEntry, match="no compare run"):
        oa.a2(toy_inputs)


def test_b1_refusal_cut_and_empty(toy_inputs):
    r = oa.b1(toy_inputs)
    t = r.tables[entry_file("B1")]
    assert _row(t, "0-2")["refusal_share"] == pytest.approx(1 / 3)
    mid = _row(t, "3-4")                     # p_cut, p_empty, p_second
    assert (mid["cut_off_share"], mid["empty_share"], mid["clean_list_share"]) == pytest.approx((1 / 3, 1 / 3, 1 / 3))
    # the cut answer "Xavier Xu; Ann Adams; Yara Yo" scores 2 names (the half-written last one is dropped)
    assert toy_inputs.open.set_index("paper_id").loc["p_cut", "n_names"] == 2
    assert _row(t, ALL)["mean_n_names_listed"] == pytest.approx(13 / 6)   # 6 answers with names, 13 names
    assert r.examples == ["p_refuse", "p_cut", "p_empty"]       # one of each kind first: refusal, cut_off, (preamble), empty


def test_b2_counts_papers_not_mentions(toy_inputs):
    r = oa.b2(toy_inputs)
    t = r.tables[entry_file("B2")]
    top = t.iloc[0]
    assert (top["rank"], top["name"], top["n_papers"], top["n_bins"], top["first_paper_id"]) == (1, "James A. Hamilton", 2, 2, "p_dflt1")
    assert set(r.examples) == {"p_dflt1", "p_dflt2"}
    assert "Y. Liu" not in set(t["name"])                # a true author is never a made-up name


def test_b2_keeps_only_the_top_names(toy_inputs):
    toy_inputs.settings = {**toy_inputs.settings, "top_names": 2}
    assert len(oa.b2(toy_inputs).tables[entry_file("B2")]) == 2


def test_b3_near_miss_of_the_plan(toy_inputs):
    """True "A. Smith; B. Jones", answer "J. Smith; B. Jones": the made-up J. Smith has the surname of the true
    A. Smith, who is not named."""
    assert oa.near_misses(["J. Smith"], ["A. Smith"]) == [("J. Smith", "A. Smith")]
    assert oa.near_misses(["J. Smyth"], ["A. Smith"]) == []
    assert oa.near_misses(["Xavier Xu"], []) == []
    # the surname of a true author who IS named (B. Jones matched, so not in unretrieved) is no near miss
    assert oa.near_misses(["J. Jones"], ["A. Smith"]) == []
    assert oa.near_misses(["", "et al.", "..."], ["A. Smith"]) == []           # a name without letters never counts
    r = oa.b3(toy_inputs)
    low = _row(r.tables[entry_file("B3")], "0-2")
    # 0-2: p_near (1 made-up, a near miss) and p_dflt1 (2 made-up, none); p_refuse has none
    assert (low["n_with_made_up"], low["n_near_miss_papers"], low["near_miss_share"]) == (2, 1, 0.5)
    assert (low["n_made_up_names"], low["n_near_miss_names"]) == (3, 1)
    assert r.examples == ["p_near"] and "J. Smith (true: A. Smith)" in r.notes["p_near"][0]


def test_surname_is_the_shown_form_key_of_the_project():
    """The surname rule is the project's identity key (names.shown_key, the shown form "initial. surname"), so a
    particle stays out, initials in the middle do not matter, and a nickname in brackets does not become a surname
    (author_key of the stored text "Sanghyun (Hugh) Kim" is hugh_s; the shown "S. Kim" keys kim_s)."""
    assert oa.surname("R. V. D. Wijngaard") == "wijngaard" and oa.surname("Suzanne Duijst") == "duijst"
    assert oa.surname("P. van Gelderen") == "gelderen" and oa.surname("J. D. de Zwart") == "zwart"
    assert oa.surname("Sanghyun (Hugh) Kim") == "kim" and oa.surname("S. Kim") == "kim"
    assert oa.surname("Arndt") == "arndt" and oa.surname("") == "" and oa.surname("...") == ""
    assert oa.near_misses(["J. Kim"], ["Sanghyun (Hugh) Kim"]) == [("J. Kim", "Sanghyun (Hugh) Kim")]
    assert oa.near_misses(["S. van der Wijngaard"], ["R. V. D. Wijngaard"]) == [("S. van der Wijngaard", "R. V. D. Wijngaard")]


def test_b4_first_name_and_positions(toy_inputs):
    r = oa.b4(toy_inputs)
    t, pos = r.tables[entry_file("B4")], r.tables[entry_file("B4", POSITIONS)]
    mid = _row(t, "3-4")    # p_cut (Xavier Xu first; Ann Adams at 2), p_second (Bo Kim first = true author 2), p_empty (no names)
    assert mid["n_with_names"] == 2 and mid["fa1_share"] == 0 and mid["first_is_any_true_share"] == 0.5
    assert mid["first_author_anywhere_share"] == 1.0
    # p_near: B. Jones at 2 of the model's list and 2 of the true list; p_second: Bo Kim 1 -> 2, Ann Lee 2 -> 1
    pairs = {(int(a), int(b)): int(n) for a, b, n in pos.itertuples(index=False)}
    assert pairs[(2, 2)] >= 1 and pairs[(1, 2)] >= 1 and pairs[(2, 1)] >= 1
    assert int(pos["n_pairs"].sum()) == _row(t, ALL)["n_matched"]
    assert r.examples == ["p_second"]


def test_c1_cut_share_per_team_size(toy_inputs):
    t = oa.c1(toy_inputs).tables[entry_file("C1")]
    assert list(t["team_size"]) == ["1", "2-3", "4-8", "9-20", ALL]
    two = _row(t, "2-3", "team_size")
    assert (two["n"], two["n_cut"]) == (7, 1) and two["cut_share"] == pytest.approx(1 / 7)
    assert _row(t, "4-8", "team_size")["n"] == 0 and math.isnan(_row(t, "4-8", "team_size")["cut_share"])


def test_c1_team_size_outside_the_bins_is_other():
    assert oa.team_size_bin(1, [[1, 1], [2, 3]]) == "1" and oa.team_size_bin(3, [[1, 1], [2, 3]]) == "2-3"
    assert oa.team_size_bin(25, [[1, 1], [2, 3]]) == OTHER


def test_c2_stop_length_and_missing_reason(toy_inputs):
    toy_inputs.open.loc[toy_inputs.open["paper_id"] == "p_empty", "finish_reason"] = None
    t = oa.c2(toy_inputs).tables[entry_file("C2")]
    a = _row(t, ALL)
    assert (a["n"], a["n_stop"], a["n_length"], a["n_other"]) == (8, 6, 1, 1)


def test_c3_text_and_level_changes(toy_inputs):
    t = oa.c3(toy_inputs).tables[entry_file("C3")]
    a = _row(t, ALL)
    # p_near answered the same; p_r2 answered "Li Wei; Q. Zed; R. Yu; S. Vo" (R2 -> R1)
    assert (a["n"], a["n_changed"], a["n_level_changed"], a["n_flag_mismatch"]) == (2, 1, 1, 0)


def test_c3_counts_a_stored_flag_that_disagrees(toy_inputs):
    toy_inputs.noise.loc[toy_inputs.noise["paper_id"] == "p_near", "changed"] = 1
    assert _row(oa.c3(toy_inputs).tables[entry_file("C3")], ALL)["n_flag_mismatch"] == 1


def test_c3_levels_come_from_the_panel_not_the_stored_noise_counts(toy_inputs):
    """The noise rows are scored by the same panel as the first answers (inputs.score_open): a stored count of the
    re-run that says otherwise does not change the level comparison, and unscored rows skip the entry."""
    from elm.stages.analysis.inputs import score_open
    from .conftest import open_row
    stale = [{**open_row("p_near"), "changed": 0, "m": 2, "h": 0, "u": 0, "hr2": 0.0}]   # stored as R2; the panel says R1
    toy_inputs.noise, counts = score_open(stale, toy_inputs.papers)
    assert counts["n_rescore_mismatch"] == 1
    a = _row(oa.c3(toy_inputs).tables[entry_file("C3")], ALL)
    assert (a["n"], a["n_changed"], a["n_level_changed"]) == (1, 0, 0)
    toy_inputs.noise = pd.DataFrame(stale)                      # not scored: no recall_level column
    with pytest.raises(SkipEntry, match="noise re-run rows"):
        oa.c3(toy_inputs)


def test_c3_duplicate_noise_rows_keep_the_last(toy_inputs):
    extra = toy_inputs.noise[toy_inputs.noise["paper_id"] == "p_near"]
    toy_inputs.noise = pd.concat([toy_inputs.noise, extra], ignore_index=True)
    assert _row(oa.c3(toy_inputs).tables[entry_file("C3")], ALL)["n"] == 2


def test_missing_or_empty_inputs_skip_the_entry(toy_inputs):
    toy_inputs.missing[NOISE] = "open_results_noise.jsonl is missing or empty"
    with pytest.raises(SkipEntry, match="noise"):
        oa.c3(toy_inputs)
    toy_inputs.missing[OPEN] = "open_results.jsonl is missing or empty"
    for f in (oa.a1, oa.b1, oa.b2, oa.b3, oa.b4, oa.c1, oa.c2):
        with pytest.raises(SkipEntry, match="no open answers"):
            f(toy_inputs)


def test_a_column_the_run_did_not_write_skips_the_entry(toy_inputs):
    toy_inputs.open = toy_inputs.open.drop(columns=["finish_reason"])
    with pytest.raises(SkipEntry, match="finish_reason"):
        oa.c2(toy_inputs)
