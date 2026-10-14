"""The label rules of plan v3 on toy tables (elm.stages.label.rules): every branch, the mass rule,
the floor tightening and the known-positive check."""

import math

import pandas as pd
import pytest

from elm.stages.label import rules
from elm.stages.label.results import CONTROL, EXCLUDED, GUARD, TARGET

R = rules.DEFAULT_RULES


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
    assert rules.mc_team_summary([], 0.5)["mc_n_orders"] == 0


def test_outcome_plain_and_tightened():
    assert [rules.outcome(a, 0.9, R) for a in range(5)] == ["fail", "fail", "uncertain", "pass", "strong"]
    assert [rules.outcome(a, 0.9, R, tightened=True) for a in range(5)] == ["fail", "fail", "uncertain", "uncertain", "strong"]
    assert rules.outcome(4, 0.4, R, tightened=True) == "uncertain"       # a = 4 but p_true below 0.5
    assert rules.outcome(4, math.nan, R, tightened=True) == "uncertain"
    assert rules.outcome(4, math.nan, R) == "strong"                     # the plain rule ignores p_true


def test_groups():
    assert rules.group("R2", "fail") == GUARD and rules.group("R2", "strong") == GUARD
    assert rules.group("R0", "pass") == TARGET and rules.group("R1", "strong") == TARGET
    assert rules.group("R0", "fail") == CONTROL and rules.group("R1", "fail") == CONTROL
    assert rules.group("R0", "uncertain") == EXCLUDED


def _table(floor_a, other_a=(4, 3, 2, 1, 4), p_true=0.9):
    rows = [{"paper_id": f"f{i}", "citation_bin": "0-2", "recall_level": "R0", "mc_team_a": a, "mc_team_p_true": p_true}
            for i, a in enumerate(floor_a)]
    rows += [{"paper_id": f"o{i}", "citation_bin": "513-1024", "recall_level": "R2" if i == 4 else "R0",
              "mc_team_a": a, "mc_team_p_true": p_true} for i, a in enumerate(other_a)]
    return pd.DataFrame(rows)


def test_floor_check_keeps_the_plain_rule_when_the_floor_bin_rarely_passes():
    df, checks = rules.apply_rules(_table([4] + [0] * 19), R)                # 1 of 20 = 5%
    assert checks["floor"] == {"bin": "0-2", "n": 20, "pass_rate": 0.05, "max_pass_rate": 0.1, "tightened": False, "rule_applied": "plain"}
    assert list(df.set_index("paper_id").loc[["o0", "o1", "o2", "o3"], "mc_team_outcome"]) == ["strong", "pass", "uncertain", "fail"]
    assert list(df.set_index("paper_id").loc[["o0", "o1", "o2", "o3", "o4"], "group"]) == [TARGET, TARGET, EXCLUDED, CONTROL, GUARD]
    assert checks["known_positive"] == {"n_guard": 1, "pass_rate": 1.0, "min_pass_rate": 0.9, "passed": True}


def test_floor_check_tightens_every_label_when_the_floor_bin_passes_too_often():
    df, checks = rules.apply_rules(_table([4, 3, 0, 0, 0], other_a=(4, 3, 4, 1, 4), p_true=0.6), R)   # 40% > 10%
    assert checks["floor"]["tightened"] is True and checks["floor"]["rule_applied"] == "tightened"
    out = df.set_index("paper_id")["mc_team_outcome"]
    assert out["f0"] == "strong" and out["f1"] == "uncertain"           # a = 3 no longer passes
    assert out["o0"] == "strong" and out["o1"] == "uncertain" and out["o3"] == "fail"
    low = _table([4, 0, 0, 0, 0], other_a=(4,), p_true=0.3)             # a = 4 but p_true 0.3: uncertain, excluded
    df2, _ = rules.apply_rules(low, R)
    assert set(df2["mc_team_outcome"]) == {"uncertain", "fail"} and df2.set_index("paper_id").loc["o0", "group"] == EXCLUDED


def test_known_positive_check_fails_when_guard_papers_do_not_pass_and_is_skipped_without_them():
    t = _table([0] * 10, other_a=(1, 1, 4))
    t.loc[t["paper_id"].isin(["o0", "o1", "o2"]), "recall_level"] = "R2"
    _, checks = rules.apply_rules(t, R)
    assert checks["known_positive"]["pass_rate"] == pytest.approx(1 / 3) and checks["known_positive"]["passed"] is False
    _, checks = rules.apply_rules(_table([0] * 3, other_a=(1,)), R)
    assert checks["known_positive"] == {"n_guard": 0, "pass_rate": None, "min_pass_rate": 0.9, "passed": None}
    _, checks = rules.apply_rules(_table([], other_a=(4,)), R)             # no floor papers: cannot tighten
    assert checks["floor"]["pass_rate"] is None and checks["floor"]["tightened"] is False


def test_load_rules_merges_base_yaml_over_the_defaults():
    r = rules.load_rules()
    assert set(r) == set(R) and set(r["tightened"]) == {"min_orders", "min_p_true"}
    assert r["pass_min_orders"] <= r["strong_orders"] and 0 < r["floor_max_pass_rate"] < 1
