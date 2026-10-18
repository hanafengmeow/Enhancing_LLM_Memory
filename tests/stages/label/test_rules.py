"""The label rules of plan v3 on toy tables (elm.stages.label.rules): every branch, the mass rule, ties, NaN and
missing readings, the completeness of the orders, both labels, the floor check (with R2 papers in the floor bin
and the tightened rate the split reads), the known-positive and letter-mass checks, and the thresholds' checks."""

import math

import pandas as pd
import pytest

from elm.stages.label import rules
from elm.stages.label.results import KNOWN, NOTSURE, RECALLED, UNKNOWN

R = rules.load_rules()   # the thresholds of config/base.yaml -> label
THR = R["recall_failure_threshold"]


def test_recall_levels():
    assert rules.recall_level(0, 1.0, THR) == "R0" and rules.recall_level(None, 1.0, THR) == "R0"
    assert rules.recall_level(1, 0.8, THR) == "R1" and rules.recall_level(2, 0.51, THR) == "R1"
    assert rules.recall_level(2, 0.5, THR) == "R2" and rules.recall_level(3, 0.0, THR) == "R2"
    assert rules.recall_level(1, 0.6, 0.7) == "R2"                       # the threshold is a parameter, with no default


def test_an_answer_naming_true_authors_without_hr2_is_refused_not_r2():
    """LAB-M3: m = 2 with HR2 missing (None) or NaN used to give R2 (NaN > 0.5 is false) or a TypeError."""
    for hr2 in (None, math.nan, "n/a"):
        with pytest.raises(ValueError, match="names 2 true authors but its HR2"):
            rules.recall_level(2, hr2, THR)
    assert rules.recall_level(0, math.nan, THR) == "R0"                  # no true author named: HR2 is not needed


def test_mc_team_summary_counts_orders_margins_and_the_mass_rule(toy):
    s = rules.mc_team_summary(toy.mc_rows("p", [0.7, 0.6, 0.3, 0.9], [0.2, 0.3, 0.5, 0.05]), 0.5)
    assert s["mc_team_a"] == 3 and s["mc_team_p_true"] == pytest.approx(0.625) and s["mc_team_p_min"] == 0.3
    assert s["mc_team_margin"] == pytest.approx((0.5 + 0.3 - 0.2 + 0.85) / 4)
    assert s["mc_team_consistent_wrong"] is False and s["mc_n_orders"] == 4 and s["mc_n_low_mass"] == 0
    assert s["mc_orders_complete"] is True and s["mc_team_n_ties"] == 0
    # an order with letter mass below the minimum is not won, even if the true letter is the likeliest
    low = rules.mc_team_summary(toy.mc_rows("p", [0.7, 0.6, 0.8, 0.3], [0.2, 0.3, 0.1, 0.5], mass=[0.95, 0.95, 0.4, 0.95]), 0.5)
    assert low["mc_team_a"] == 2 and low["mc_n_low_mass"] == 1 and low["mc_team_mass_min"] == 0.4
    # the same false team chosen in 3 orders = consistent_wrong; probabilities as a list in A-D order work too
    cw = rules.mc_team_summary(toy.mc_rows("p", [0.1] * 4, [0.6] * 4, chosen_team=[3, 3, 3, 0]), 0.5)
    assert cw["mc_team_consistent_wrong"] is True and cw["mc_team_a"] == 0
    rows = toy.mc_rows("p", [0.9] * 4, [0.05] * 4)
    for r in rows:
        r["probs"] = [r["probs"][L] for L in "ABCD"]
    assert rules.mc_team_summary(rows, 0.5)["mc_team_a"] == 4
    # no probabilities at all: nothing won, means empty, every order counts as low mass (no letter answer shown)
    none = rules.mc_team_summary([{**r, "probs": None} for r in rows], 0.5)
    assert none["mc_team_a"] == 0 and math.isnan(none["mc_team_p_true"]) and math.isnan(none["mc_team_mass_min"])
    assert none["mc_n_low_mass"] == 4
    assert rules.mc_team_summary([], 0.5)["mc_n_orders"] == 0 and rules.mc_team_summary([], 0.5)["mc_orders_complete"] is False


def test_a_nan_or_missing_letter_mass_never_counts_as_enough(toy):
    """LAB-M2: a NaN mass (what a table gives for a row without one) compared with 0.5 is never below it, so it
    used to count as enough mass and the order could be won. Now it is not won, counts as a low-mass order and is
    left out of mass_min; a missing mass (None) is read the same way, and so is a NaN letter probability."""
    rows = toy.mc_rows("p", [0.9] * 4, [0.05] * 4, mass=[math.nan, None, 0.97, 0.97])
    s = rules.mc_team_summary(rows, 0.5)
    assert s["mc_team_a"] == 2 and s["mc_n_low_mass"] == 2 and s["mc_team_mass_min"] == 0.97
    rows = toy.mc_rows("p", [0.9] * 4, [0.05] * 4)
    rows[0]["probs"] = {**rows[0]["probs"], "C": math.nan}               # one letter without a finite probability
    s = rules.mc_team_summary(rows, 0.5)
    assert s["mc_team_a"] == 3 and s["mc_team_p_true"] == pytest.approx(0.9) and s["mc_n_low_mass"] == 1


def test_a_tie_of_the_top_letters_is_no_choice(toy):
    """LAB-M4: bf16 letter probabilities can be exactly equal. A tie of the true letter with a false one is not
    won (as before); a tie between two false letters names no false team, so it never feeds consistent_wrong (the
    stored ``chosen`` takes the first letter, a letter-order bias). Here team 3 leads alone in two orders and ties
    with team 1 in a third: two choices of team 3 are not three, so no consistent_wrong; ties are counted."""
    rows = toy.mc_rows("p", [0.4] * 4, [0.4] * 4)                         # the true letter tied with team 1 in every order
    tie = rules.mc_team_summary(rows, 0.5)
    assert tie["mc_team_a"] == 0 and tie["mc_team_n_ties"] == 4 and not tie["mc_team_consistent_wrong"]
    rows = toy.mc_rows("p", [0.1] * 4, [0.3] * 4, chosen_team=[3, 3, 3, 3])
    for k, r in enumerate(rows):
        team3, team1 = "ABCD"[r["order"].index(3)], "ABCD"[r["order"].index(1)]
        r["probs"][team3] = 0.5
        if k == 2:
            r["probs"][team1] = 0.5                                       # team 1 ties team 3 in the third order
        if k == 3:
            r["probs"][team3] = 0.2                                       # team 1 leads alone in the fourth
    s = rules.mc_team_summary(rows, 0.5)
    assert s["mc_team_n_ties"] == 1 and s["mc_team_consistent_wrong"] is False and s["mc_team_a"] == 0


def test_orders_are_complete_only_with_exactly_four_distinct_order_indexes(toy):
    rows = toy.mc_rows("p", [0.9] * 4, [0.05] * 4)
    assert rules.orders_complete(rows) is True
    assert rules.orders_complete(rows[:3]) is False                                  # fewer
    assert rules.orders_complete(rows + rows[:1]) is False                           # more, a repeat
    assert rules.orders_complete(rows[:3] + [{**rows[3], "order_index": 0}]) is False   # four rows, a repeat
    assert rules.orders_complete(rows[:3] + [{**rows[3], "order_index": None}]) is False
    assert rules.orders_complete(rows[:3] + [{**rows[3], "order_index": math.nan}]) is False   # LAB-M2: NaN is no index
    assert rules.orders_complete([{**r, "order_index": r["order_index"] + 10} for r in rows]) is True   # any four distinct
    assert rules.mc_team_summary(rows[:3], 0.5)["mc_orders_complete"] is False
    assert rules.mc_team_summary(rows[:3], 0.5)["mc_team_a"] == 3                    # the other numbers are still kept


def test_outcome_plain_and_tightened():
    assert [rules.outcome(a, 0.9, R) for a in range(5)] == ["fail", "fail", "uncertain", "pass", "strong"]
    assert [rules.outcome(a, 0.9, R, tightened=True) for a in range(5)] == ["fail", "fail", "uncertain", "uncertain", "strong"]
    assert rules.outcome(4, 0.4, R, tightened=True) == "uncertain"       # a = 4 but p_true below 0.5
    assert rules.outcome(4, math.nan, R, tightened=True) == "uncertain"
    assert rules.outcome(4, math.nan, R) == "strong"                     # the plain rule ignores p_true
    assert rules.outcome(4, 0.9, R, complete=False) == rules.outcome(4, 0.9, R, tightened=True, complete=False) == "incomplete"


def test_groups():
    assert rules.group("R2", "fail") == RECALLED and rules.group("R2", "strong") == RECALLED
    assert rules.group("R0", "pass") == KNOWN and rules.group("R1", "strong") == KNOWN
    assert rules.group("R0", "fail") == UNKNOWN and rules.group("R1", "fail") == UNKNOWN
    assert rules.group("R0", "uncertain") == NOTSURE
    assert rules.group("R0", "incomplete") == rules.group("R1", "incomplete") == NOTSURE
    assert rules.group("R2", "incomplete") == RECALLED                              # a recalled paper needs no multiple choice


def _table(floor_a, other_a=(4, 3, 2, 1, 4), p_true=0.9, complete=True):
    rows = [{"paper_id": f"f{i}", "citation_bin": "0-2", "recall_level": "R0", "mc_team_a": a, "mc_team_p_true": p_true}
            for i, a in enumerate(floor_a)]
    rows += [{"paper_id": f"o{i}", "citation_bin": "513-1024", "recall_level": "R2" if i == 4 else "R0",
              "mc_team_a": a, "mc_team_p_true": p_true} for i, a in enumerate(other_a)]
    for r in rows:
        r.update({"mc_orders_complete": complete, "mc_n_orders": 4, "mc_n_low_mass": 0})
    return pd.DataFrame(rows)


def test_both_labels_are_written_and_the_floor_check_only_records_its_rate():
    df, checks = rules.apply_rules(_table([4] + [0] * 19), R)                # 1 of 20 = 5%: the plain labels hold
    assert checks["floor"] == {"bin": "0-2", "n": 20, "pass_rate": 0.05, "max_pass_rate": 0.1, "exceeded": False,
                               "pass_rate_tight": 0.05, "exceeded_tight": False, "n_not_recalled": 20,
                               "pass_rate_not_recalled": 0.05, "pass_rate_not_recalled_tight": 0.05}
    s = df.set_index("paper_id")
    assert list(s.loc[["o0", "o1", "o2", "o3"], "mc_team_outcome"]) == ["strong", "pass", "uncertain", "fail"]
    assert list(s.loc[["o0", "o1", "o2", "o3", "o4"], "group"]) == [KNOWN, KNOWN, NOTSURE, UNKNOWN, RECALLED]
    assert list(s.loc[["o0", "o1", "o2", "o3"], "mc_team_outcome_tight"]) == ["strong", "uncertain", "uncertain", "fail"]
    assert list(s.loc[["o0", "o1", "o2", "o3", "o4"], "group_tight"]) == [KNOWN, NOTSURE, NOTSURE, UNKNOWN, RECALLED]
    assert checks["known_positive"] == {"n_recalled": 1, "pass_rate": 1.0, "min_pass_rate": 0.9, "passed": True}
    assert checks["letter_mass"] == {"n_orders": 100, "low_mass_share": 0.0, "max_share": 0.1, "passed": True}
    assert checks["incomplete"] == {"n": 0}


def test_an_exceeded_floor_check_relabels_nobody_and_says_whether_the_tightened_rate_is_above_too():
    """LAB-I1: ``exceeded`` (plain rate) and ``exceeded_tight`` (the tightened rate) are what the split reads. Here
    the floor bin passes 2 of 5 under the plain rule (40%) and 1 of 5 under the tightened one (20%): both above 10%."""
    df, checks = rules.apply_rules(_table([4, 3, 0, 0, 0], other_a=(4, 3, 4, 1, 4), p_true=0.6), R)   # 40% > 10%
    assert checks["floor"]["exceeded"] is True and checks["floor"]["pass_rate"] == 0.4 and checks["floor"]["pass_rate_tight"] == 0.2
    assert checks["floor"]["exceeded_tight"] is True
    assert "tightened" not in checks["floor"] and "rule_applied" not in checks["floor"]
    s = df.set_index("paper_id")
    assert s.loc["f1", "mc_team_outcome"] == "pass" and s.loc["f1", "group"] == KNOWN          # plain: unchanged
    assert s.loc["f1", "mc_team_outcome_tight"] == "uncertain" and s.loc["f1", "group_tight"] == NOTSURE
    assert s.loc["o0", "mc_team_outcome_tight"] == "strong" and s.loc["o3", "mc_team_outcome_tight"] == "fail"
    low = _table([4, 0, 0, 0, 0], other_a=(4,), p_true=0.3)             # a = 4 but p_true 0.3: tight = uncertain, notsure
    df2, checks2 = rules.apply_rules(low, R)
    s2 = df2.set_index("paper_id")
    assert s2.loc["o0", ["mc_team_outcome", "group"]].tolist() == ["strong", KNOWN]
    assert s2.loc["o0", ["mc_team_outcome_tight", "group_tight"]].tolist() == ["uncertain", NOTSURE]
    assert checks2["floor"]["exceeded"] is True and checks2["floor"]["exceeded_tight"] is False   # 20% plain, 0% tightened


def test_recalled_papers_in_the_floor_bin_are_left_out_of_the_not_recalled_rate():
    """LAB-M6: two R2 papers of the floor bin pass (they recall the authors: a pass for a reason), 1 of the 8 R0
    papers passes. The plan's rate is 3 of 10 = 30%; over the R0/R1 papers only, 1 of 8 = 12.5%."""
    t = _table([4, 4, 4] + [0] * 7, other_a=(4,))
    t.loc[t["paper_id"].isin(["f0", "f1"]), "recall_level"] = "R2"
    floor = rules.apply_rules(t, R)[1]["floor"]
    assert floor["pass_rate"] == pytest.approx(0.3) and floor["n_not_recalled"] == 8
    assert floor["pass_rate_not_recalled"] == pytest.approx(1 / 8) and floor["exceeded"] is True


def test_incomplete_papers_are_notsure_under_both_rules_and_left_out_of_the_rates():
    t = _table([4, 4, 0, 0], other_a=(4, 4, 4, 1, 4))
    t.loc[t["paper_id"].isin(["f0", "o0", "o4"]), "mc_orders_complete"] = False   # a floor pass, a known paper, the recalled one
    df, checks = rules.apply_rules(t, R)
    s = df.set_index("paper_id")
    for pid in ("f0", "o0"):
        assert s.loc[pid, ["mc_team_outcome", "group", "mc_team_outcome_tight", "group_tight"]].tolist() == ["incomplete", NOTSURE] * 2
    assert s.loc["o4", ["mc_team_outcome", "group", "mc_team_outcome_tight", "group_tight"]].tolist() == ["incomplete", RECALLED] * 2
    assert checks["incomplete"] == {"n": 3}
    assert checks["floor"]["n"] == 4 and checks["floor"]["pass_rate"] == pytest.approx(1 / 3)   # f1 of f1, f2, f3
    assert checks["known_positive"] == {"n_recalled": 0, "pass_rate": None, "min_pass_rate": 0.9, "passed": None}


def test_known_positive_and_letter_mass_checks_fail_or_are_skipped():
    t = _table([0] * 10, other_a=(1, 1, 4))
    t.loc[t["paper_id"].isin(["o0", "o1", "o2"]), "recall_level"] = "R2"
    _, checks = rules.apply_rules(t, R)
    assert checks["known_positive"]["pass_rate"] == pytest.approx(1 / 3) and checks["known_positive"]["passed"] is False
    _, checks = rules.apply_rules(_table([0] * 3, other_a=(1,)), R)
    assert checks["known_positive"] == {"n_recalled": 0, "pass_rate": None, "min_pass_rate": 0.9, "passed": None}
    _, checks = rules.apply_rules(_table([], other_a=(4,)), R)             # no floor papers: nothing to compare
    assert checks["floor"]["pass_rate"] is None and checks["floor"]["exceeded"] is None and checks["floor"]["exceeded_tight"] is None
    t = _table([0] * 4, other_a=(4,))
    t["mc_n_low_mass"] = [1, 0, 0, 0, 0]                                   # 1 of 20 orders = 5%: fine
    assert rules.apply_rules(t, R)[1]["letter_mass"] == {"n_orders": 20, "low_mass_share": 0.05, "max_share": 0.1, "passed": True}
    t["mc_n_low_mass"] = [4, 0, 0, 0, 0]                                   # 20%: failed
    assert rules.apply_rules(t, R)[1]["letter_mass"]["passed"] is False
    t["mc_n_orders"] = 0
    assert rules.apply_rules(t, R)[1]["letter_mass"] == {"n_orders": 0, "low_mass_share": None, "max_share": 0.1, "passed": None}


def test_load_rules_reads_base_yaml_and_stops_without_a_key_or_with_a_wrong_one(monkeypatch):
    """No silent defaults: every threshold comes from config/base.yaml -> label; a missing section or key, a
    misspelt key and a floor bin that is no citation bin (LAB-M6: "0_2" would disable the floor check) stop the run."""
    from elm.common.config import ConfigError, load_config
    r = rules.load_rules()
    assert set(r) == set(rules.RULE_KEYS) and set(r["tightened"]) == set(rules.TIGHTENED_KEYS)
    assert 0 < r["low_mass_max_share"] < 1
    assert r["pass_min_orders"] <= r["strong_orders"] and 0 < r["floor_max_pass_rate"] < 1
    full = load_config()
    cases = [({k: v for k, v in full["label"].items() if k != "floor_bin"}, "floor_bin"),
             ({**full["label"], "tightened": {"min_orders": 4}}, "tightened.min_p_true"),
             ({**full["label"], "floor_bin": "0_2"}, r"floor_bin '0_2' is not a citation bin"),
             ({**full["label"], "floor_max_pas_rate": 0.2}, r"unknown keys \['floor_max_pas_rate'\]"),
             ({**full["label"], "tightened": {"min_orders": 4, "min_p_true": 0.5, "min_ptrue": 0.6}}, "min_ptrue")]
    for label, msg in cases:
        monkeypatch.setattr(rules, "load_config", lambda label=label: {**full, "label": label})
        with pytest.raises(ConfigError, match=msg):
            rules.load_rules()
    monkeypatch.setattr(rules, "load_config", lambda: {k: v for k, v in full.items() if k != "label"})
    with pytest.raises(ConfigError, match="no 'label' section"):
        rules.load_rules()


def test_the_letter_mass_of_the_other_kinds_is_reported_and_never_fails_the_checks(toy):
    s = rules.kind_summary(toy.mc_rows("p", [0.7] * 4, [0.1] * 4, mass=[0.3, 0.9, 0.9, 0.9], kind="team_b"), 0.5,
                           ("a", "p", "n", "low", "complete"))
    assert s == {"a": 3, "p": pytest.approx(0.7), "n": 4, "low": 1, "complete": True}
    assert rules.kind_summary([], 0.5, ("a", "p", "n", "low", "complete"))["low"] == 0
    t = _table([0] * 4, other_a=(4,))
    assert rules.apply_rules(t, R)[1]["letter_mass_other_kinds"] == {
        k: {"n_orders": 0, "low_mass_share": None, "max_share": 0.1, "over_max": None} for k in ("team_b", "coauthor")}
    t["mc_team_b_n_orders"], t["mc_team_b_n_low_mass"] = [4, 4, 0, 0, 0], [0, 1, 0, 0, 0]     # 1 of 8 = 12.5%
    t["mc_coauthor_n_orders"], t["mc_coauthor_n_low_mass"] = [4, 0, 0, 0, 0], [0, 0, 0, 0, 0]
    checks = rules.apply_rules(t, R)[1]
    assert checks["letter_mass_other_kinds"]["team_b"] == {"n_orders": 8, "low_mass_share": 0.125, "max_share": 0.1, "over_max": True}
    assert checks["letter_mass_other_kinds"]["coauthor"]["over_max"] is False
    assert checks["letter_mass"]["passed"] is True                       # the team kind's check is untouched
