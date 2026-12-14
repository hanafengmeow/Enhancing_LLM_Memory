"""papers.py: a paper's measures are the means over its answers on each side; precision skips the answers without
names; gained and lost follow the user's formulas."""

import pytest

from analysis.score.answers import METRICS, score_answer
from analysis.score.papers import mean_metrics, paper_row
from analysis.score.results import PAPER_COLUMNS

GOLD = ["Ann Lee", "Bo Park", "Cy Diaz", "Di Evans"]
PAPER = {"paper_id": "p1", "part": "tune", "group": "known", "citation_bin": "0-2", "block_id": 1, "authors": GOLD}
NO_READER = {"read": 0, "rule_agrees": 0, "cut_before_final": 0}


def _scored(*texts):
    return [score_answer(GOLD, t, "stop") for t in texts]


def test_the_mean_over_the_orders():
    """4 orders: 2 true names, 1 true name and 1 made-up, "none", 1 made-up name. M: (2 + 1 + 0 + 0) / 4."""
    got = mean_metrics(_scored("Ann Lee; Bo Park", "Ann Lee; Zed Nobody", "none", "Zed Nobody"))
    assert got["m"] == 0.75 and got["h"] == 0.5 and got["names"] == 1.25 and got["any"] == 0.5 and got["no_names"] == 0.25
    assert got["coverage"] == (0.5 + 0.25 + 0 + 0) / 4 and got["recall"] == pytest.approx((2 / 4 + 1 / 5 + 0 + 0) / 4)
    assert got["precision"] == pytest.approx((1 + 0.5 + 0) / 3)                           # the order without names is left out
    assert list(got) == list(METRICS)
    assert mean_metrics(_scored("none", ""))["precision"] is None and mean_metrics(_scored("none"))["m"] == 0
    with pytest.raises(ValueError, match="without an answer"):
        mean_metrics([])


def test_a_paper_s_row_and_its_gained_and_lost():
    """The baseline names no true author (base_any 0); the method names one in 3 of 4 orders: gained 0.75, lost 0."""
    row = paper_row(PAPER, _scored("Zed Nobody"), _scored("Ann Lee", "Ann Lee; Bo Park", "A. Lee", "none"), 4,
                    {"read": 2, "rule_agrees": 1, "cut_before_final": 1})
    assert list(row) == list(PAPER_COLUMNS)
    assert (row["orders"], row["baseline_answers"], row["method_answers"]) == (4, 1, 4)
    assert (row["baseline_any"], row["method_any"], row["gained"], row["lost"]) == (0, 0.75, 0.75, 0)
    assert (row["baseline_m"], row["method_m"], row["method_m_strict"], row["baseline_precision"]) == (0, 1.0, 0.75, 0)
    assert (row["method_read"], row["method_rule_agrees"], row["method_cut_before_final"]) == (2, 1, 1)
    back = paper_row(PAPER, _scored("Ann Lee"), _scored("Ann Lee", "none", "none", "Zed Nobody"), 4, NO_READER)
    assert (back["gained"], back["lost"]) == (0, 0.75)                                      # base_any 1, method_any 0.25
    same = paper_row(PAPER, _scored("none"), _scored("none"), 0, NO_READER)                 # not asked: one answer without names
    assert (same["gained"], same["lost"], same["orders"], same["method_answers"]) == (0, 0, 0, 1)
    assert same["baseline_precision"] is None and same["method_precision"] is None and same["method_no_names"] == 1
