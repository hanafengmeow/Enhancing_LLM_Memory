"""The probability rule: an answer's log p is its mean per token, end token included; a list's is the mean of its
answers' (each answer once); higher first, then the earliest; a list without log p is refused."""

import pytest

from gen_select.group.rankings.probability import answer_logp, order_key, score

LISTS = [{"list_id": 0, "mean_logp": -2.0, "first_sample": 0}, {"list_id": 1, "mean_logp": -0.5, "first_sample": 1},
         {"list_id": 2, "mean_logp": -0.5, "first_sample": 2}]


def test_the_order_and_the_refusal():
    assert [lst["list_id"] for lst in sorted(LISTS, key=order_key)] == [1, 2, 0]
    with pytest.raises(ValueError):
        order_key({"list_id": 3, "mean_logp": None, "first_sample": 3})


def test_mean_logp_is_the_mean_of_each_answers_mean_end_token_included():
    rows = [{"token_logp": [-1.0, -1.0, -1.0], "end_logp": -1.0},        # answer mean -1
            {"token_logp": [-4.0], "end_logp": -2.0}]                    # answer mean -3
    assert answer_logp(rows[1]) == pytest.approx(-3.0)
    assert score(rows) == pytest.approx(-2.0)                            # pooled tokens would give -10/6
    assert score([*rows, {"token_logp": None, "end_logp": None}]) is None
