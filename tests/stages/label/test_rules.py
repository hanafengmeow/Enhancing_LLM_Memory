"""The label rules of plan v3 on toy tables (elm.stages.label.rules): every branch, the mass rule,
the completeness of the orders, both labels, the floor check, the known-positive and letter-mass checks."""

import math

import pandas as pd
import pytest

from elm.stages.label import rules
from elm.stages.label.results import CONTROL, EXCLUDED, GUARD, TARGET

R = rules.load_rules()   # the thresholds of config/base.yaml -> label


def test_recall_levels():
    assert rules.recall_level(0, 1.0) == "R0" and rules.recall_level(None, 1.0) == "R0"
    assert rules.recall_level(1, 0.8) == "R1" and rules.recall_level(2, 0.51) == "R1"
    assert rules.recall_level(2, 0.5) == "R2" and rules.recall_level(3, 0.0) == "R2"
    assert rules.recall_level(1, 0.6, threshold=0.7) == "R2"            # the threshold is a parameter


def test_mc_team_summary_counts_orders_margins_and_the_mass_rule(toy):
    s = rules.mc_team_summary(toy.mc_rows("p", [0.7, 0.6, 0.3, 0.9], [0.2, 0.3, 0.5, 0.05]), 0.5)
    assert s["mc_team_a"] == 3 and s["mc_team_p_true"] == pytest.approx(0.625) and s["mc_team_p_min"] == 0.3
    assert s["mc_team_margin"] == pytest.approx((0.5 + 0.3 - 0.2 + 0.85) / 4)
    assert s["mc_team_consistent_wrong"] is False and s["mc_n_orders"] == 4 and s["mc_n_low_mass"] == 0
    assert s["mc_orders_complete"] is True
    # an order with letter mass below the minimum is not won, even if the true letter is the likeliest
    low = rules.mc_team_summary(toy.mc_rows("p", [0.7, 0.6, 0.8, 0.3], [0.2, 0.3, 0.1, 0.5], mass=[0.95, 0.95, 0.4, 0.95]), 0.5)
    assert low["mc_team_a"] == 2 and low["mc_n_low_mass"] == 1 and low["mc_team_mass_min"] == 0.4
    # a tie is not a win; the mass defaults to the sum of the four probabilities
    tie = rules.mc_team_summary(toy.mc_rows("p", [0.4] * 4, [0.4] * 4), 0.5)
    assert tie["mc_team_a"] == 0 and tie["mc_team_mass_min"] == pytest.approx(0.82)
    # the same false team chosen in 3 orders = consistent_wrong; probabilities as a list in A-D order work too
    cw = rules.mc_team_summary(toy.mc_rows("p", [0.1] * 4, [0.6] * 4, chosen_team=[3, 3, 3, 0]), 0.5)
    assert cw["mc_team_consistent_wrong"] is True and cw["mc_team_a"] == 0
    rows = toy.mc_rows("p", [0.9] * 4, [0.05] * 4)
    for r in rows:
        r["probs"] = [r["probs"][L] for L in "ABCD"]
    assert rules.mc_team_summary(rows, 0.5)["mc_team_a"] == 4
    # no probabilities at all: nothing won, means empty
    none = rules.mc_team_summary([{**r, "probs": None} for r in rows], 0.5)
    assert none["mc_team_a"] == 0 and math.isnan(none["mc_team_p_true"]) and math.isnan(none["mc_team_mass_min"])
    assert rules.mc_team_summary([], 0.5)["mc_n_orders"] == 0 and rules.mc_team_summary([], 0.5)["mc_orders_complete"] is False


def test_orders_are_complete_only_with_exactly_four_distinct_order_indexes(toy):
    rows = toy.mc_rows("p", [0.9] * 4, [0.05] * 4)
    assert rules.orders_complete(rows) is True
    assert rules.orders_complete(rows[:3]) is False                                  # fewer
    assert rules.orders_complete(rows + rows[:1]) is False                           # more, a duplicate
    assert rules.orders_complete(rows[:3] + [{**rows[3], "order_index": 0}]) is False   # four rows, a duplicate
    assert rules.orders_complete(rows[:3] + [{**rows[3], "order_index": None}]) is False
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
    assert rules.group("R2", "fail") == GUARD and rules.group("R2", "strong") == GUARD
    assert rules.group("R0", "pass") == TARGET and rules.group("R1", "strong") == TARGET
    assert rules.group("R0", "fail") == CONTROL and rules.group("R1", "fail") == CONTROL
    assert rules.group("R0", "uncertain") == EXCLUDED
    assert rules.group("R0", "incomplete") == rules.group("R1", "incomplete") == EXCLUDED
    assert rules.group("R2", "incomplete") == GUARD                              # a recalled paper needs no multiple choice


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
                               "pass_rate_tight": 0.05}
    s = df.set_index("paper_id")
    assert list(s.loc[["o0", "o1", "o2", "o3"], "mc_team_outcome"]) == ["strong", "pass", "uncertain", "fail"]
    assert list(s.loc[["o0", "o1", "o2", "o3", "o4"], "group"]) == [TARGET, TARGET, EXCLUDED, CONTROL, GUARD]
    assert list(s.loc[["o0", "o1", "o2", "o3"], "mc_team_outcome_tight"]) == ["strong", "uncertain", "uncertain", "fail"]
    assert list(s.loc[["o0", "o1", "o2", "o3", "o4"], "group_tight"]) == [TARGET, EXCLUDED, EXCLUDED, CONTROL, GUARD]
    assert checks["known_positive"] == {"n_guard": 1, "pass_rate": 1.0, "min_pass_rate": 0.9, "passed": True}
    assert checks["letter_mass"] == {"n_orders": 100, "low_mass_share": 0.0, "max_share": 0.1, "passed": True}
    assert checks["incomplete"] == {"n": 0}


def test_an_exceeded_floor_check_relabels_nobody_the_tight_columns_are_there_either_way():
    df, checks = rules.apply_rules(_table([4, 3, 0, 0, 0], other_a=(4, 3, 4, 1, 4), p_true=0.6), R)   # 40% > 10%
    assert checks["floor"]["exceeded"] is True and checks["floor"]["pass_rate"] == 0.4 and checks["floor"]["pass_rate_tight"] == 0.2
    assert "tightened" not in checks["floor"] and "rule_applied" not in checks["floor"]
    s = df.set_index("paper_id")
    assert s.loc["f1", "mc_team_outcome"] == "pass" and s.loc["f1", "group"] == TARGET          # plain: unchanged
    assert s.loc["f1", "mc_team_outcome_tight"] == "uncertain" and s.loc["f1", "group_tight"] == EXCLUDED
    assert s.loc["o0", "mc_team_outcome_tight"] == "strong" and s.loc["o3", "mc_team_outcome_tight"] == "fail"
    low = _table([4, 0, 0, 0, 0], other_a=(4,), p_true=0.3)             # a = 4 but p_true 0.3: tight = uncertain, excluded
    df2, _ = rules.apply_rules(low, R)
    s2 = df2.set_index("paper_id")
    assert s2.loc["o0", ["mc_team_outcome", "group"]].tolist() == ["strong", TARGET]
    assert s2.loc["o0", ["mc_team_outcome_tight", "group_tight"]].tolist() == ["uncertain", EXCLUDED]


def test_incomplete_papers_are_excluded_under_both_rules_and_left_out_of_the_rates():
    t = _table([4, 4, 0, 0], other_a=(4, 4, 4, 1, 4))
    t.loc[t["paper_id"].isin(["f0", "o0", "o4"]), "mc_orders_complete"] = False   # a floor pass, a target, the guard
    df, checks = rules.apply_rules(t, R)
    s = df.set_index("paper_id")
    for pid in ("f0", "o0"):
        assert s.loc[pid, ["mc_team_outcome", "group", "mc_team_outcome_tight", "group_tight"]].tolist() == ["incomplete", EXCLUDED] * 2
    assert s.loc["o4", ["mc_team_outcome", "group", "mc_team_outcome_tight", "group_tight"]].tolist() == ["incomplete", GUARD] * 2
    assert checks["incomplete"] == {"n": 3}
    assert checks["floor"]["n"] == 4 and checks["floor"]["pass_rate"] == pytest.approx(1 / 3)   # f1 of f1, f2, f3
    assert checks["known_positive"] == {"n_guard": 0, "pass_rate": None, "min_pass_rate": 0.9, "passed": None}


def test_known_positive_and_letter_mass_checks_fail_or_are_skipped():
    t = _table([0] * 10, other_a=(1, 1, 4))
    t.loc[t["paper_id"].isin(["o0", "o1", "o2"]), "recall_level"] = "R2"
    _, checks = rules.apply_rules(t, R)
    assert checks["known_positive"]["pass_rate"] == pytest.approx(1 / 3) and checks["known_positive"]["passed"] is False
    _, checks = rules.apply_rules(_table([0] * 3, other_a=(1,)), R)
    assert checks["known_positive"] == {"n_guard": 0, "pass_rate": None, "min_pass_rate": 0.9, "passed": None}
    _, checks = rules.apply_rules(_table([], other_a=(4,)), R)             # no floor papers: nothing to compare
    assert checks["floor"]["pass_rate"] is None and checks["floor"]["exceeded"] is None
    t = _table([0] * 4, other_a=(4,))
    t["mc_n_low_mass"] = [1, 0, 0, 0, 0]                                   # 1 of 20 orders = 5%: fine
    assert rules.apply_rules(t, R)[1]["letter_mass"] == {"n_orders": 20, "low_mass_share": 0.05, "max_share": 0.1, "passed": True}
    t["mc_n_low_mass"] = [4, 0, 0, 0, 0]                                   # 20%: failed
    assert rules.apply_rules(t, R)[1]["letter_mass"]["passed"] is False
    t["mc_n_orders"] = 0
    assert rules.apply_rules(t, R)[1]["letter_mass"] == {"n_orders": 0, "low_mass_share": None, "max_share": 0.1, "passed": None}


def test_cohen_kappa():
    assert rules.cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert rules.cohen_kappa([True, True, False, False], [False, False, True, True]) == -1.0
    assert rules.cohen_kappa([True, True, False, False], [True, False, True, False]) == 0.0     # chance
    assert rules.cohen_kappa([1, 1, 0], [1, 0, 0]) == pytest.approx((2 / 3 - 4 / 9) / (5 / 9))   # 0.4
    assert math.isnan(rules.cohen_kappa([], [])) and math.isnan(rules.cohen_kappa([True, True], [True, True]))


def test_second_draw_labels_and_stats(toy):
    # a with no second draw: all empty; b both pass; c pass then fail; d fail then pass; e fail under both;
    # f guard disagreeing; g incomplete second draw; h incomplete first draw
    t = _table([], other_a=(4, 4, 3, 1, 1, 4, 4, 4))
    t["recall_level"] = ["R0", "R0", "R1", "R0", "R0", "R2", "R0", "R0"]
    t["mc_team_b_a"] = [math.nan, 4, 0, 4, 1, 0, 4, 4]
    t["mc_team_b_p_true"] = [math.nan, 0.9, 0.1, 0.8, 0.2, 0.1, 0.9, 0.9]
    t["mc_team_b_n_orders"] = [0, 4, 4, 4, 4, 4, 3, 4]
    t["mc_team_b_complete"] = [False, True, True, True, True, True, False, True]
    t.loc[t["paper_id"] == "o7", "mc_orders_complete"] = False
    df, checks = rules.apply_rules(t, R)
    s = df.set_index("paper_id")
    assert s.loc["o0", ["mc_team_b_a", "mc_team_b_p_true", "mc_team_b_outcome", "pass_agree", "strong_both", "group_both"]].isna().all()
    assert s.loc["o1", ["mc_team_b_outcome", "pass_agree", "strong_both", "group_both"]].tolist() == ["strong", "both", True, TARGET]
    assert s.loc["o2", ["mc_team_outcome", "mc_team_b_outcome", "pass_agree", "strong_both", "group_both"]].tolist() == ["pass", "fail", "one", False, EXCLUDED]
    assert s.loc["o3", ["mc_team_b_outcome", "pass_agree", "group", "group_both"]].tolist() == ["strong", "one", CONTROL, EXCLUDED]
    assert s.loc["o4", ["mc_team_b_outcome", "pass_agree", "strong_both", "group_both"]].tolist() == ["fail", "neither", False, CONTROL]
    assert s.loc["o5", ["pass_agree", "group", "group_both"]].tolist() == ["one", GUARD, GUARD]
    assert s.loc["o6", "mc_team_b_outcome"] == "incomplete" and s.loc["o6", ["pass_agree", "strong_both", "group_both"]].isna().all()
    assert s.loc["o7", ["mc_team_outcome", "mc_team_b_outcome"]].tolist() == ["incomplete", "strong"] and s.loc["o7", ["pass_agree", "group_both"]].isna().all()
    assert s["group"].tolist() == [TARGET, TARGET, TARGET, CONTROL, CONTROL, GUARD, TARGET, EXCLUDED]   # the first draw decides
    # kappa over the 5 compared: observed agreement 2/5; pass rates 3/5 and 2/5 -> chance 0.48
    assert checks["second_draw"] == {"n_second_draw": 7, "n_compared": 5, "n_both": 1, "n_one": 3, "n_neither": 1,
                                     "pass_agree_rate": 0.4, "pass_kappa": pytest.approx((0.4 - 0.48) / 0.52),
                                     "strong_both_share": 0.2}
    # a table without the second draw's inputs: the columns are there and empty, the check counts nothing
    df0, checks0 = rules.apply_rules(_table([0] * 3, other_a=(4,)), R)
    assert df0[list(rules.SECOND_DRAW_COLUMNS)].isna().all().all()
    assert checks0["second_draw"] == {"n_second_draw": 0, "n_compared": 0, "n_both": 0, "n_one": 0, "n_neither": 0,
                                      "pass_agree_rate": None, "pass_kappa": None, "strong_both_share": None}


def test_load_rules_reads_base_yaml_and_stops_without_a_key(monkeypatch):
    """No silent defaults: every threshold comes from config/base.yaml -> label, and a missing section or key
    stops the run."""
    from elm.common.config import ConfigError, load_config
    r = rules.load_rules()
    assert set(r) == set(rules.RULE_KEYS) and set(r["tightened"]) == set(rules.TIGHTENED_KEYS)
    assert 0 < r["low_mass_max_share"] < 1
    assert r["pass_min_orders"] <= r["strong_orders"] and 0 < r["floor_max_pass_rate"] < 1
    full = load_config()
    monkeypatch.setattr(rules, "load_config", lambda: {**full, "label": {k: v for k, v in full["label"].items() if k != "floor_bin"}})
    with pytest.raises(ConfigError, match="floor_bin"):
        rules.load_rules()
    monkeypatch.setattr(rules, "load_config", lambda: {**full, "label": {**full["label"], "tightened": {"min_orders": 4}}})
    with pytest.raises(ConfigError, match="tightened.min_p_true"):
        rules.load_rules()
    monkeypatch.setattr(rules, "load_config", lambda: {k: v for k, v in full.items() if k != "label"})
    with pytest.raises(ConfigError, match="no 'label' section"):
        rules.load_rules()


def test_the_letter_mass_of_the_other_kinds_is_reported_and_never_fails_the_checks(toy):
    s = rules.second_draw_summary(toy.mc_rows("p", [0.7] * 4, [0.1] * 4, mass=[0.3, 0.9, 0.9, 0.9], kind="team_b"), 0.5)
    assert s["mc_team_b_n_orders"] == 4 and s["mc_team_b_n_low_mass"] == 1
    assert rules.second_draw_summary([], 0.5)["mc_team_b_n_low_mass"] == 0
    t = _table([0] * 4, other_a=(4,))
    assert rules.apply_rules(t, R)[1]["letter_mass_other_kinds"] == {
        k: {"n_orders": 0, "low_mass_share": None, "max_share": 0.1, "over_max": None} for k in ("team_b", "coauthor")}
    t["mc_team_b_n_orders"], t["mc_team_b_n_low_mass"] = [4, 4, 0, 0, 0], [0, 1, 0, 0, 0]     # 1 of 8 = 12.5%
    t["mc_coauthor_n_orders"], t["mc_coauthor_n_low_mass"] = [4, 0, 0, 0, 0], [0, 0, 0, 0, 0]
    checks = rules.apply_rules(t, R)[1]
    assert checks["letter_mass_other_kinds"]["team_b"] == {"n_orders": 8, "low_mass_share": 0.125, "max_share": 0.1, "over_max": True}
    assert checks["letter_mass_other_kinds"]["coauthor"]["over_max"] is False
    assert checks["letter_mass"]["passed"] is True                       # the team kind's check is untouched
