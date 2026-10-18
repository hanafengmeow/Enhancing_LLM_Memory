"""The second draw of the false lists (elm.stages.label.second_draw): the outcome under it, the agreement of the
pass label, Cohen's kappa, and group_both, the same verdict under both draws (symmetric since 2026-10-14)."""

import math

import pandas as pd
import pytest

from elm.stages.label import second_draw
from elm.stages.label.results import KNOWN, NOTSURE, RECALLED, SECOND_DRAW_COLUMNS, UNKNOWN
from elm.stages.label.rules import apply_rules, load_rules

R = load_rules()


def _labelled(first_a, recall, second_a, second_p=0.9, second_complete=None, first_complete=None):
    """A table labelled by the team rules (first draw) with the second draw's inputs: one paper per entry."""
    n = len(first_a)
    t = pd.DataFrame({"paper_id": [f"o{i}" for i in range(n)], "citation_bin": "513-1024", "recall_level": recall,
                      "mc_team_a": first_a, "mc_team_p_true": 0.9, "mc_orders_complete": first_complete or [True] * n,
                      "mc_n_orders": 4, "mc_n_low_mass": 0, "mc_team_b_a": second_a,
                      "mc_team_b_p_true": [math.nan if math.isnan(a) else second_p for a in second_a],
                      "mc_team_b_n_orders": [0 if math.isnan(a) else 4 for a in second_a], "mc_team_b_n_low_mass": 0,
                      "mc_team_b_complete": second_complete or [not math.isnan(a) for a in second_a]})
    return second_draw.second_draw_labels(apply_rules(t, R)[0], R).set_index("paper_id")


def test_cohen_kappa():
    assert second_draw.cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert second_draw.cohen_kappa([True, True, False, False], [False, False, True, True]) == -1.0
    assert second_draw.cohen_kappa([True, True, False, False], [True, False, True, False]) == 0.0     # chance
    assert second_draw.cohen_kappa([1, 1, 0], [1, 0, 0]) == pytest.approx((2 / 3 - 4 / 9) / (5 / 9))   # 0.4
    assert math.isnan(second_draw.cohen_kappa([], [])) and math.isnan(second_draw.cohen_kappa([True, True], [True, True]))


def test_second_draw_labels_and_stats():
    # a with no second draw: all empty; b both pass; c pass then fail; d fail then pass; e fail under both;
    # f recalled disagreeing; g incomplete second draw; h incomplete first draw
    s = _labelled([4, 4, 3, 1, 1, 4, 4, 4], ["R0", "R0", "R1", "R0", "R0", "R2", "R0", "R0"],
                  [math.nan, 4, 0, 4, 1, 0, 4, 4], second_complete=[False, True, True, True, True, True, False, True],
                  first_complete=[True] * 7 + [False])
    assert s.loc["o0", list(SECOND_DRAW_COLUMNS)].isna().all()
    assert s.loc["o1", ["mc_team_b_outcome", "pass_agree", "strong_both", "group_both"]].tolist() == ["strong", "both", True, KNOWN]
    assert s.loc["o2", ["mc_team_outcome", "mc_team_b_outcome", "pass_agree", "strong_both", "group_both"]].tolist() == ["pass", "fail", "one", False, NOTSURE]
    assert s.loc["o3", ["mc_team_b_outcome", "pass_agree", "group", "group_both"]].tolist() == ["strong", "one", UNKNOWN, NOTSURE]
    assert s.loc["o4", ["mc_team_b_outcome", "pass_agree", "strong_both", "group_both"]].tolist() == ["fail", "neither", False, UNKNOWN]
    assert s.loc["o5", ["pass_agree", "group", "group_both"]].tolist() == ["one", RECALLED, RECALLED]
    assert s.loc["o6", "mc_team_b_outcome"] == "incomplete" and s.loc["o6", ["pass_agree", "strong_both", "group_both"]].isna().all()
    assert s.loc["o7", ["mc_team_outcome", "mc_team_b_outcome"]].tolist() == ["incomplete", "strong"] and s.loc["o7", ["pass_agree", "group_both"]].isna().all()
    assert s["group"].tolist() == [KNOWN, KNOWN, KNOWN, UNKNOWN, UNKNOWN, RECALLED, KNOWN, NOTSURE]   # the first draw decides
    # kappa over the 5 compared: observed agreement 2/5; pass rates 3/5 and 2/5 -> chance 0.48
    assert second_draw.second_draw_stats(s.reset_index()) == {
        "n_second_draw": 7, "n_compared": 5, "n_both": 1, "n_one": 3, "n_neither": 1, "pass_agree_rate": 0.4,
        "pass_kappa": pytest.approx((0.4 - 0.48) / 0.52), "strong_both_share": 0.2}


def test_group_both_is_symmetric():
    """LAB-M5 (user, 2026-10-14): a stable unknown fails (a <= 1) under BOTH draws. A R0 paper failing the first
    draw (a = 1, unknown) and uncertain under the second (a = 2), and the paper uncertain first and failing second,
    are both notsure now (the first used to stay unknown: both draws "neither" pass). Pass under both: known;
    fail under both: unknown; a recalled paper: recalled whatever the draws say."""
    s = _labelled([1, 2, 1, 2, 3, 0, 1], ["R0", "R0", "R0", "R1", "R0", "R2", "R1"], [2, 1, 0, 2, 4, 2, 4])
    assert s["group"].tolist() == [UNKNOWN, NOTSURE, UNKNOWN, NOTSURE, KNOWN, RECALLED, UNKNOWN]
    assert s["pass_agree"].tolist() == ["neither", "neither", "neither", "neither", "both", "neither", "one"]
    assert s["group_both"].tolist() == [NOTSURE, NOTSURE, UNKNOWN, NOTSURE, KNOWN, RECALLED, NOTSURE]
    assert second_draw.group_both("R1", "fail", "fail") == UNKNOWN and second_draw.group_both("R0", "strong", "pass") == KNOWN
    assert second_draw.group_both("R0", "uncertain", "uncertain") == NOTSURE and second_draw.group_both("R2", "fail", "pass") == RECALLED


def test_a_table_without_the_second_draw_gets_empty_columns():
    t = pd.DataFrame({"paper_id": ["a"], "citation_bin": "0-2", "recall_level": "R0", "mc_team_a": 4, "mc_team_p_true": 0.9,
                      "mc_orders_complete": True, "mc_n_orders": 4, "mc_n_low_mass": 0})
    df = second_draw.second_draw_labels(apply_rules(t, R)[0], R)
    assert df[list(SECOND_DRAW_COLUMNS)].isna().all().all()
    assert second_draw.second_draw_stats(df) == {"n_second_draw": 0, "n_compared": 0, "n_both": 0, "n_one": 0, "n_neither": 0,
                                                 "pass_agree_rate": None, "pass_kappa": None, "strong_both_share": None}
    empty = second_draw.second_draw_summary([], 0.5)
    assert tuple(empty) == second_draw.SECOND_DRAW_INPUTS and math.isnan(empty["mc_team_b_a"])
    assert (empty["mc_team_b_n_orders"], empty["mc_team_b_n_low_mass"], empty["mc_team_b_complete"]) == (0, 0, False)
