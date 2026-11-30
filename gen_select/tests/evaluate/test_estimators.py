"""estimators.py, the module's worked example: (a) the mean per answer, (b) the pooled list (true authors named by any
answer, made-up people counted once), (c) the best answer (most M, then fewest H, then the earliest); the orders
(sample order first, seeded by the paper, the same in every call) and k above the answers left out."""

import math

import pytest

from gen_select.evaluate.estimators import ANSWER, BEST, POOLED, paper_orders, paper_values
from gen_select.evaluate.scoring import score_paper

TRUE = ["Ada Lovelace", "C. Babbage"]
ANSWERS = [("Ada Lovelace; John Smith", "stop"), ("Charles Babbage; J. Smith", "stop"), ("Mary Jones", "stop")]


def _values(ks, orders):
    return paper_values(TRUE, score_paper(TRUE, ANSWERS), ks, orders)


def test_the_worked_example_in_sample_order():
    v = _values([2, 3, 4], [[0, 1, 2]])
    assert v[(ANSWER, None)]["m"] == pytest.approx(2 / 3)
    p2 = v[(POOLED, 2)]
    assert (p2["n_names"], p2["m"], p2["h"], p2["u"]) == (3, 2, 1, 0) and p2["hr2"] == pytest.approx(1 / 3)
    b2 = v[(BEST, 2)]
    assert (b2["m"], b2["h"]) == (1, 1) and b2["hr2"] == pytest.approx(2 / 3)       # the tie goes to the earlier
    p3 = v[(POOLED, 3)]
    assert (p3["n_names"], p3["h"]) == (4, 2)                                       # Mary Jones joins
    assert (POOLED, 4) not in v and (BEST, 4) not in v                              # k above the 3 answers


def test_values_are_averaged_over_the_orders():
    v = _values([1], [[0, 1, 2], [2, 0, 1]])
    assert v[(POOLED, 1)]["m"] == pytest.approx((1 + 0) / 2)
    assert v[(POOLED, 1)]["named_any"] == pytest.approx(0.5)


def test_a_strictly_better_later_answer_is_best():
    answers = [("John Smith", "stop"), ("Ada Lovelace; C. Babbage", "stop")]
    v = paper_values(TRUE, score_paper(TRUE, answers), [2], [[0, 1]])
    assert v[(BEST, 2)]["perfect"] == 1.0


def test_hr4_leaves_out_lists_with_no_name():
    answers = [("I do not know.", "stop"), ("John Smith", "stop")]
    v = paper_values(TRUE, score_paper(TRUE, answers), [1], [[0, 1], [1, 0]])
    assert v[(ANSWER, None)]["hr4"] == 1.0 and v[(POOLED, 1)]["hr4"] == 1.0
    v = paper_values(TRUE, score_paper(TRUE, answers[:1]), [1], [[0]])
    assert math.isnan(v[(ANSWER, None)]["hr4"]) and math.isnan(v[(POOLED, 1)]["hr4"])


def test_orders_start_with_the_sample_order_and_depend_on_the_paper_only():
    a, b = paper_orders(5, 3, 1, "p1"), paper_orders(5, 3, 1, "p1")
    assert a == b and a[0] == [0, 1, 2, 3, 4] and sorted(a[1]) == [0, 1, 2, 3, 4]
    assert paper_orders(5, 3, 1, "p2") != a and paper_orders(5, 3, 2, "p1") != a


def test_people_come_from_the_k_answers_taken_only():
    """Rule A is not transitive (shared_core.authorship.people): "Richard B. James" matches "James R. Busch" and "James R. Lang"
    (read surname first), which do not match each other. With it among the answers taken, the three are one person;
    without it, two. An answer not taken (index 0) never joins them (Codex's review, 2026-11-02)."""
    answers = [("Richard B. James", "stop"), ("James R. Busch", "stop"), ("James R. Lang", "stop")]
    scored = score_paper(TRUE, answers)
    assert paper_values(TRUE, scored, [2], [[1, 2, 0]])[(POOLED, 2)]["h"] == 2
    assert paper_values(TRUE, scored, [3], [[0, 1, 2]])[(POOLED, 3)]["h"] == 1


def test_pooled_m_is_the_union_of_the_answers_matches_and_u_the_rest():
    """Two answers naming the same true author count it once (a union, not a sum); U = true authors - M."""
    answers = [("Ada Lovelace", "stop"), ("A. Lovelace; John Smith", "stop")]
    v = paper_values(TRUE, score_paper(TRUE, answers), [2], [[0, 1]])[(POOLED, 2)]
    assert (v["m"], v["u"], v["h"]) == (1, 1, 1)


def test_u_comes_from_the_true_authors_named_not_from_the_people():
    """Two true authors whose names are one person under rule A (same surname and first initial) are still two true
    authors named: M 2, U 0 (code-review, 2026-11-02)."""
    true = ["Ada Lovelace", "Alan Lovelace"]
    v = paper_values(true, score_paper(true, [("Ada Lovelace; Alan Lovelace", "stop")]), [1], [[0]])[(POOLED, 1)]
    assert (v["m"], v["u"]) == (2, 0)
