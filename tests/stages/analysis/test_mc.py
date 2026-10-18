"""The entries read from the multiple choice (stages/analysis/mc.py): recognition per bin with the label stage's rules
(a paper passing 3 of 4 orders; a low letter mass costs an order; NaN probabilities win nothing), the letter bias, team
vs team_b disagreeing, the known group; the skips without rows."""

import pandas as pd
import pytest

from elm.stages.analysis import mc
from elm.stages.analysis.inputs import MC, SkipEntry
from elm.stages.analysis.results import ALL, NONE_LETTER, entry_file

from .conftest import mc_rows


def _row(table, value, column="bin"):
    return table[table[column] == value].iloc[0]


def test_d1_pass_three_of_four_orders(toy_inputs):
    r = mc.d1(toy_inputs)
    t = r.tables[entry_file("D1")]
    low = _row(t, "0-2")   # p_near a = 3 (pass), p_refuse a = 4 (strong), p_dflt1 a = 1 (fail)
    assert (low["n"], low["n_complete"], low["n_pass"], low["n_strong"]) == (3, 3, 2, 1)
    assert low["pass_share"] == pytest.approx(2 / 3) and low["mean_a"] == pytest.approx(8 / 3)
    assert low["pass_share_tight"] == pytest.approx(1 / 3)          # the tightened rule needs a = 4
    mid = _row(t, "3-4")   # p_cut has 2 orders only: incomplete, no outcome
    assert (mid["n"], mid["n_complete"]) == (3, 0) and pd.isna(mid["pass_share"])
    labels = toy_inputs.labels().set_index("paper_id")
    assert labels.loc["p_near", "mc_team_outcome"] == "pass" and labels.loc["p_cut", "mc_team_outcome"] == "incomplete"
    assert "p_near" in r.examples


def test_d1_a_low_letter_mass_costs_the_order(toy_inputs):
    """The label rule, not a copy: p_refuse wins all four orders, but order 2 has a letter mass of 0.4 (below
    label.letter_mass_min) -> a = 3, pass instead of strong."""
    team = toy_inputs.mc["team"]
    team = team[team["paper_id"] != "p_refuse"]
    toy_inputs.mc["team"] = pd.concat([team, pd.DataFrame(mc_rows("p_refuse", [1, 1, 1, 1], mass=[1, 1, 0.4, 1]))],
                                      ignore_index=True)
    labels = toy_inputs.labels().set_index("paper_id")
    assert (labels.loc["p_refuse", "mc_team_a"], labels.loc["p_refuse", "mc_team_outcome"]) == (3, "pass")


def test_d1_nan_probabilities_win_nothing(toy_inputs):
    team = toy_inputs.mc["team"].copy()
    nan = {"A": float("nan"), "B": 0.1, "C": 0.1, "D": 0.1}
    team["probs"] = [nan if p == "p_r2" else probs for p, probs in zip(team["paper_id"], team["probs"])]
    toy_inputs.mc["team"] = team
    assert toy_inputs.labels().set_index("paper_id").loc["p_r2", "mc_team_a"] == 0


def test_d2_letter_bias(toy_inputs):
    """A model that always says A: every order chooses A, so A's chosen share is 1 and only the orders with the true
    list at A are right."""
    rows = []
    for pid in ("p_near", "p_refuse"):
        rows += mc_rows(pid, [1, 1, 1, 1], chosen=["A"] * 4)
    rows[-1]["chosen"] = None                         # no letter found: counted under "none"
    toy_inputs.mc = {"team": pd.DataFrame(rows)}
    r = mc.d2(toy_inputs)
    t = r.tables[entry_file("D2")]
    a, none = _row(t, "A", "letter"), _row(t, NONE_LETTER, "letter")
    assert (a["n_orders"], a["n_chosen"], none["n_chosen"]) == (8, 7, 1)
    assert a["n_true_here"] == 2 and a["accuracy_true_here"] == 1.0
    assert _row(t, "B", "letter")["accuracy_true_here"] == 0.0
    assert r.examples == ["p_near"] and "order 0: A" in r.notes["p_near"][0]   # p_refuse's last order has no letter


def test_d3_team_and_team_b_disagree(toy_inputs):
    r = mc.d3(toy_inputs)
    t = r.tables[entry_file("D3")]
    a = _row(t, ALL)
    # p_near passes the first draw (a = 3) and fails the second (a = 1): one; p_refuse passes both: both
    assert (a["n_second_draw"], a["n_compared"], a["n_both"], a["n_one"], a["n_neither"]) == (2, 2, 1, 1, 0)
    assert a["pass_agree_rate"] == 0.5
    assert r.examples == ["p_near"] and "second draw: a = 1" in r.notes["p_near"][1]


def test_d3_all_row_is_the_label_stages_pass_agreement(toy_inputs):
    from elm.stages.label.results import pass_agreement
    labels = toy_inputs.labels()
    expected = pass_agreement(labels[labels["mc_team_b_a"].notna()])
    a = _row(mc.d3(toy_inputs).tables[entry_file("D3")], ALL).to_dict()
    assert {k: a[k] for k in expected} == expected


def test_d4_groups_equal_a_label_run_of_the_same_filter_run(tmp_dir):
    """The known, unknown, recalled and notsure counts of D4 are those a label run (scripts/label/make.py on the same
    filter run, no gap run) writes in paper_labels.csv."""
    from elm.stages.label import pipeline as label_pipeline
    from .conftest import toy_files, toy_papers, write_run
    flt = write_run(tmp_dir / "filter", toy_files())
    out = label_pipeline.make(str(flt), out_dir=tmp_dir / "label",
                              papers=pd.DataFrame(toy_papers())[["paper_id", "citation_bin", "field"]])
    labels = pd.read_csv(out / "paper_labels.csv", dtype={"paper_id": str})
    from elm.stages.analysis import pipeline
    run = pipeline.run_analysis(filter_run=str(flt), papers=toy_papers(), run_dir=tmp_dir / "out", entries=["D4"])
    d4 = pd.read_csv(run / entry_file("D4"), dtype={"bin": str}).set_index("bin")
    for b, g in labels.groupby("citation_bin"):
        counts = g["group"].value_counts()
        assert (d4.loc[b, "n_known"], d4.loc[b, "n_unknown"], d4.loc[b, "n_recalled"], d4.loc[b, "n_notsure"]) == tuple(
            int(counts.get(k, 0)) for k in ("known", "unknown", "recalled", "notsure")), b
    assert d4.loc[ALL, "n_known"] == int((labels["group"] == "known").sum()) == 2


def test_d3_is_skipped_without_team_b(toy_inputs):
    del toy_inputs.mc["team_b"]
    with pytest.raises(SkipEntry, match="team_b"):
        mc.d3(toy_inputs)


def test_d4_known_group(toy_inputs):
    r = mc.d4(toy_inputs)
    t = r.tables[entry_file("D4")]
    low = _row(t, "0-2")   # p_near R1 + pass, p_refuse R0 + strong: known papers; p_dflt1 R0 + fail: unknown
    assert (low["n_known"], low["n_known_r0"], low["n_known_r1"], low["n_unknown"]) == (2, 1, 1, 1)
    assert low["n_known_tight"] == 1                 # p_near (a = 3) is not a pass under the tightened rule
    high = _row(t, "4097+")  # p_r2 is R2: recalled even with a strong pass
    assert (high["n_known"], high["n_recalled"]) == (0, 1)
    assert set(r.examples) == {"p_near", "p_refuse"}


def test_no_multiple_choice_skips_every_d_entry(toy_inputs):
    toy_inputs.mc = {}
    toy_inputs.missing[MC] = "mc_results.jsonl is missing or empty"
    for f in (mc.d1, mc.d2, mc.d3, mc.d4):
        with pytest.raises(SkipEntry, match="multiple choice"):
            f(toy_inputs)


def test_no_team_rows_skips_d1(toy_inputs):
    del toy_inputs.mc["team"]
    with pytest.raises(SkipEntry, match="kind 'team'"):
        mc.d1(toy_inputs)
