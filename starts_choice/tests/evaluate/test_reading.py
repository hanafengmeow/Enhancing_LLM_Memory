"""How a stored question is read into the option the model chose: the number it wrote, and beside it the number with
the highest probability as a whole."""

import math

import pytest

from starts_choice.evaluate.reading import READINGS, number_probabilities, order_choice, written_number


def _read(probs: dict, end=1e-9):
    """A read-out whose digits have the probabilities ``probs`` ({digit: p}); every other digit a tiny one."""
    return {"digits": [math.log(probs.get(d, 1e-12)) for d in range(10)], "end": math.log(end), "top": []}


def _question(n, text, first, second=None, shown=None):
    return {"n_options": n, "generated_text": text, "shown": shown or list(range(101, 101 + n)), "first": _read(first),
            "second": {str(d): _read(p) for d, p in (second or {}).items()}}


def test_the_written_number_is_one_number_of_the_question_or_nothing():
    q = lambda text, n=12: _question(n, text, {1: 1.0})                                    # noqa: E731
    assert [written_number(q(t)) for t in ("7", " 12\n", "1", "012")] == [7, 12, 1, 12]
    assert [written_number(q(t)) for t in ("13", "0", "", "seven", "7.", "1 2", "-3", "٣", "12 is the list")] == [None] * 9
    assert READINGS == ("written", "probable")                                              # the method's reading first


def test_a_number_s_probability_is_read_as_a_whole():
    """12 options. First position: 1 with 0.6, 2 with 0.3, 7 with 0.1. After "1": a further digit with 0.9 (2 with
    0.5, 0 with 0.3, 1 with 0.1), so the number 1 itself has 0.6 x 0.1 = 0.06, 12 has 0.6 x 0.5 = 0.30, 10 has 0.18,
    11 has 0.06. Nothing is read after 2 and 7 (they begin no number of 12 options): their factor is 1, so 2 has 0.30
    and 7 has 0.10. The model writes "1" then "2": 12; the most probable number is 2 or 12 at 0.30, the lower one."""
    q = _question(12, "12", {1: 0.6, 2: 0.3, 7: 0.1}, {1: {2: 0.5, 0: 0.3, 1: 0.1}})
    p = number_probabilities(q)
    assert sorted(p) == list(range(1, 13))
    assert p[1] == pytest.approx(0.06) and p[12] == pytest.approx(0.30) and p[10] == pytest.approx(0.18) and p[11] == pytest.approx(0.06)
    assert p[2] == pytest.approx(0.30) and p[7] == pytest.approx(0.10) and p[3] == pytest.approx(1e-12)
    assert order_choice(q, "written") == 112 and order_choice(q, "probable") == 102        # shown[11], shown[1]
    with pytest.raises(ValueError, match="unknown reading"):
        order_choice(q, "voted")


def test_with_every_digit_read_a_one_digit_number_loses_what_would_follow_it():
    q = _question(32, "4", {4: 0.5, 3: 0.5}, {3: {0: 0.2, 1: 0.2}, 4: {5: 0.25}, **{d: {} for d in (1, 2, 5, 6, 7, 8, 9)}})
    p = number_probabilities(q)
    assert p[4] == pytest.approx(0.5 * 0.75, rel=1e-6) and p[3] == pytest.approx(0.5 * 0.6, rel=1e-6) and p[30] == pytest.approx(0.1)
    assert 45 not in p and max(p) == 32


def test_a_question_without_the_read_out_it_needs_is_refused():
    with pytest.raises(ValueError, match="32 options without the read-out after the digit 3"):
        number_probabilities(_question(32, "1", {1: 1.0}, {1: {}, 2: {}}))
    assert order_choice(_question(5, "9", {3: 0.9}), "written") is None                     # no number of the question
    assert order_choice(_question(5, "9", {3: 0.9}), "probable") == 103
