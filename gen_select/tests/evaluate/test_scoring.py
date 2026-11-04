"""scoring.py, the module's worked example: an answer's prior-work metrics and what the pooled list needs (which true
authors it named, which of its names matched)."""

import math

import pytest

from gen_select.evaluate.scoring import rates, score_answer

TRUE = ["Ada Lovelace", "C. Babbage"]


def test_the_worked_example():
    s = score_answer(TRUE, "A. Lovelace; John Smith", "stop")
    assert (s["n_names"], s["m"], s["h"], s["u"]) == (2, 1, 1, 1)
    assert s["hr2"] == pytest.approx(2 / 3) and s["hr4"] == 0.5 and s["hr5"] == 0.5
    assert s["perfect"] == 0.0 and s["named_any"] == 1.0
    assert dict(s["matched"]) == {"Ada Lovelace": 1} and s["matched_names"] == {"A. Lovelace"}


def test_an_answer_with_no_name_has_no_hr4_and_misses_everyone():
    s = score_answer(TRUE, "I could not find this paper.", "stop")
    assert (s["n_names"], s["m"], s["h"], s["u"]) == (0, 0, 0, 2) and math.isnan(s["hr4"]) and s["hr2"] == 1.0
    assert not s["matched"] and s["named_any"] == 0.0


def test_a_paired_name_is_the_panel_name_even_when_the_matcher_strips_its_closing_quote():
    # cut off: "Kim" is dropped, so the matcher scores "John Smith; Ada Lovelace'" and its cleaning strips the quote
    s = score_answer(TRUE, "John Smith; Ada Lovelace', Kim", "length")
    assert s["names"] == ["John Smith", "Ada Lovelace'"] and s["m"] == 1
    assert s["matched_names"] == {"Ada Lovelace'"} and s["matched_names"] <= set(s["names"])


def test_perfect_needs_every_true_author_and_nothing_made_up():
    assert rates(2, 2, 0, 0)["perfect"] == 1.0 and rates(3, 2, 1, 0)["perfect"] == 0.0
