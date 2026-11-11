"""The total-probability rule: an answer's log p is the sum over its tokens, end token included; a set of answers
scores the log of the summed probability of its DISTINCT answers (the same tokens count once); higher first, then the
earliest; a list without log p is refused."""

import math

import pytest

from gen_select.group.rankings import RANKINGS
from gen_select.group.rankings.total_probability import NAME, answer_logp, order_key, score

LISTS = [{"list_id": 0, "total_logp": -20.0, "first_sample": 0}, {"list_id": 1, "total_logp": -5.0, "first_sample": 1},
         {"list_id": 2, "total_logp": -5.0, "first_sample": 2}]


def _row(ids, logp, end=-1.0):
    return {"token_ids": ids, "token_logp": logp, "end_logp": end}


def test_the_order_and_the_refusal():
    assert RANKINGS[NAME] is order_key
    assert [lst["list_id"] for lst in sorted(LISTS, key=order_key)] == [1, 2, 0]
    with pytest.raises(ValueError):
        order_key({"list_id": 3, "total_logp": None, "first_sample": 3})


def test_an_answers_log_p_is_the_sum_not_the_mean_and_a_cut_answer_has_no_end_token():
    assert answer_logp(_row([1, 2, 3], [-1.0, -1.0, -1.0], end=-2.0)) == pytest.approx(-5.0)    # the mean would be -1.25
    assert answer_logp(_row([1, 2, 3], [-1.0, -1.0, -1.0], end=None)) == pytest.approx(-3.0)
    assert answer_logp(_row([1], None, end=None)) is None


def test_the_worked_example_distinct_answers_add_and_the_same_tokens_count_once():
    a, b = _row([1, 2], [-5.0, -6.0]), _row([3, 4, 5], [-4.0, -5.0, -5.0])        # totals -12 and -15
    again = _row([1, 2], [-5.0, -6.01])                    # the first answer sampled again (another batch's noise)
    expected = math.log(math.exp(-12.0) + math.exp(-15.0))
    assert expected == pytest.approx(-11.95, abs=0.005)
    assert score([a, b, again]) == pytest.approx(expected)                        # not log(2 e^-12 + e^-15)
    assert score([again, b, a]) == pytest.approx(math.log(math.exp(-12.01) + math.exp(-15.0)))   # the earlier stands
    assert score([a]) == pytest.approx(-12.0)


def test_the_same_tokens_stopped_and_cut_are_two_answers_and_a_missing_log_p_gives_null():
    stopped, cut = _row([1, 2], [-5.0, -6.0], end=-1.0), _row([1, 2], [-5.0, -6.0], end=None)
    assert score([stopped, cut]) == pytest.approx(math.log(math.exp(-12.0) + math.exp(-11.0)))
    assert score([stopped, _row([9], None, end=None)]) is None


def test_far_apart_log_ps_do_not_underflow():
    assert score([_row([1], [-2000.0], end=None), _row([2], [-2001.0], end=None)]) == pytest.approx(
        -2000.0 + math.log(1 + math.exp(-1.0)))
