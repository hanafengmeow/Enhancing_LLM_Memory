"""tables.py: the bin table's means, paired differences and block bootstrap intervals; a paper without a precision is
left out and counted; the 13 bins in the dataset's order, then all."""

import numpy as np
import pytest
from shared_core.stats.paired import bootstrap_ci

from analysis.score.answers import METRICS, score_answer
from analysis.score.papers import paper_row
from analysis.score.results import ALL, BIN_COLUMNS, BINS
from analysis.score.tables import bin_row, bin_table

GOLD = ["Ann Lee", "Bo Park"]
NO_READER = {"read": 0, "rule_agrees": 0, "cut_before_final": 0}


def _row(pid, citation_bin, block, baseline, method):
    paper = {"paper_id": pid, "part": "test", "group": "known", "citation_bin": citation_bin, "block_id": block}
    return paper_row(paper, [score_answer(GOLD, baseline, "stop")], [score_answer(GOLD, m, "stop") for m in method], len(method), NO_READER)


ROWS = [_row("a", "0-2", 1, "Zed Nobody", ["Ann Lee", "Ann Lee", "none", "none"]),          # M 0 -> 0.5
        _row("b", "0-2", 1, "Ann Lee; Bo Park", ["Ann Lee", "Ann Lee; Bo Park"]),            # M 2 -> 1.5
        _row("c", "4097+", 2, "none", ["none", "none"]),                                    # no names on either side
        _row("d", "0-2", 3, "Ann Lee", ["Ann Lee; Bo Park; Zed Nobody"])]                    # M 1 -> 2


def test_the_bins_in_the_dataset_s_order_then_all():
    table = bin_table(ROWS, 200, 7, 0.95)
    assert [r["citation_bin"] for r in table] == ["0-2", "4097+", ALL] and [r["papers"] for r in table] == [3, 1, 4]
    assert all(list(r) == list(BIN_COLUMNS) for r in table) and len(BINS) == 13 and BINS[0] == "0-2" and BINS[-1] == "4097+"
    with pytest.raises(ValueError, match="unknown citation bin\\(s\\) \\['7-9'\\]"):
        bin_table([{**ROWS[0], "citation_bin": "7-9"}], 10, 0, 0.95)
    with pytest.raises(ValueError, match="no papers"):
        bin_table([], 10, 0, 0.95)


def test_means_differences_and_counts_of_the_all_row():
    total = bin_table(ROWS, 200, 7, 0.95)[-1]
    assert total["baseline_m"] == (0 + 2 + 0 + 1) / 4 and total["method_m"] == (0.5 + 1.5 + 0 + 2) / 4
    assert total["d_m"] == pytest.approx(total["method_m"] - total["baseline_m"]) == 0.25      # a mean per paper, not per 100
    assert (total["baseline_answers"], total["method_answers"]) == (4, 9)
    assert (total["baseline_answers_no_names"], total["method_answers_no_names"]) == (1, 4)    # c's greedy; a's 2 and c's 2 orders
    assert (total["baseline_papers_no_precision"], total["method_papers_no_precision"], total["d_precision_papers"]) == (1, 1, 3)
    assert total["baseline_precision"] == pytest.approx((0 + 1 + 1) / 3)                     # c is left out, not counted as 0 or 1
    assert total["method_precision"] == pytest.approx((1 + 1 + 2 / 3) / 3)
    assert total["d_precision"] == pytest.approx(((1 - 0) + (1 - 1) + (2 / 3 - 1)) / 3)
    assert total["gained"] == 0.5 and total["lost"] == 0                                    # a: (1 - 0) x 0.5
    assert (total["method_read"], total["method_rule_agrees"], total["method_cut_before_final"]) == (0, 0, 0)
    only_c = bin_row("4097+", [ROWS[2]], 50, 0, 0.95)
    assert only_c["baseline_precision"] is None and only_c["d_precision"] is None and only_c["d_precision_low"] is None
    assert only_c["d_m"] == 0 and only_c["d_precision_papers"] == 0


def test_the_interval_resamples_author_blocks():
    """The interval is the core's paired block bootstrap of the per-paper differences: a and b (one block) are drawn
    together. Papers that all share one block give an interval of no width; the same papers alone do not."""
    total = bin_table(ROWS, 500, 7, 0.95)[-1]
    d = np.array([r["method_m"] - r["baseline_m"] for r in ROWS])
    assert (total["d_m_low"], total["d_m_high"]) == bootstrap_ci(d, 500, 7, 0.95, [1, 1, 2, 3])
    assert total["d_m_low"] <= total["d_m"] <= total["d_m_high"] and total["d_m_low"] < total["d_m_high"]
    one_block = bin_table([{**r, "block_id": 9} for r in ROWS], 500, 7, 0.95)[-1]
    assert one_block["d_m_low"] == one_block["d_m_high"] == one_block["d_m"]
    alone = bin_table([{**r, "block_id": i} for i, r in enumerate(ROWS)], 500, 7, 0.95)[-1]
    assert alone["d_m_low"] < alone["d_m_high"] and (alone["d_m_low"], alone["d_m_high"]) != (total["d_m_low"], total["d_m_high"])
    assert bin_table(ROWS, 500, 8, 0.95)[-1]["d_m"] == total["d_m"]                          # the seed moves the interval only
    assert all(f"d_{x}_low" in total for x in METRICS)
