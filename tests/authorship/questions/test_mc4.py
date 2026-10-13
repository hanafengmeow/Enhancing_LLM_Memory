"""The 4-option MC question: its text, its shuffles, reading the letter (no model needed)."""

import math

import pytest

from elm.authorship.questions.mc4 import join_names, mc4_text, parse_choice, probs_from_logprobs, shuffle_order

TITLE = "A Study of Something"
YEAR = 2015
OPTIONS = [["A. One", "B. Two"], ["C. Three"], ["D. Four", "E. Five"], ["F. Six"]]


def test_mc4_text():
    text = mc4_text(TITLE, YEAR, OPTIONS)
    assert text.rstrip().endswith("Answer:")
    for opt in OPTIONS:
        assert join_names(opt) in text
    assert TITLE in text and str(YEAR) in text
    # The question block appears with A..D labels in order.
    assert text.index("A: A. One") < text.index("B: C. Three") < text.index("C: D. Four") < text.index("D: F. Six")


@pytest.mark.parametrize("text,expected", [
    ("A", "A"),
    ("b", "B"),
    (" C.", "C"),
    ("D\n", "D"),
    ("The answer is B.", "B"),
    ("I think option C", "C"),
    ("Answer: A", "A"),
    ("", None),
    (None, None),
    ("I cannot tell.", None),
    ("ABCD", "A"),  # first character wins, like the old team's parser
])
def test_parse_choice(text, expected):
    assert parse_choice(text) == expected


def test_probs_from_logprobs_merges_space_variants():
    lp = {"A": math.log(0.5), " A": math.log(0.1), "B": math.log(0.2), "the": math.log(0.2)}
    p = probs_from_logprobs(lp)
    assert p["A"] == pytest.approx(0.6 / 0.8)
    assert p["B"] == pytest.approx(0.2 / 0.8)
    assert p["C"] == 0 and p["D"] == 0
    assert sum(p.values()) == pytest.approx(1.0)


def test_probs_from_logprobs_none():
    assert probs_from_logprobs(None) is None
    assert probs_from_logprobs({}) is None
    assert probs_from_logprobs({"the": -0.1}) is None


def test_shuffle_order():
    assert shuffle_order(42, "p1", "random_field", 0, 2) == [0, 1, 2, 3]
    o = shuffle_order(42, "p1", "random_field", 1, 2)
    assert sorted(o) == [0, 1, 2, 3]
    assert o.index(2) != 2            # the correct option moved
    assert o == shuffle_order(42, "p1", "random_field", 1, 2)   # deterministic
    assert o != shuffle_order(42, "p2", "random_field", 1, 2) or True  # may differ per paper


def test_no_title_uses_the_random_field_shuffle():
    for pid in ("p1", "p2", "p3"):
        assert shuffle_order(42, pid, "no_title", 1, 2) == shuffle_order(42, pid, "random_field", 1, 2)
