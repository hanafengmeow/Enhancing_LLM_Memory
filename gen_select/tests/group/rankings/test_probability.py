"""The probability rule: higher mean log p first, then the earliest; a list without log p is refused."""

import pytest

from gen_select.group.rankings.probability import order_key

LISTS = [{"list_id": 0, "mean_logp": -2.0, "first_sample": 0}, {"list_id": 1, "mean_logp": -0.5, "first_sample": 1},
         {"list_id": 2, "mean_logp": -0.5, "first_sample": 2}]


def test_the_order_and_the_refusal():
    assert [lst["list_id"] for lst in sorted(LISTS, key=order_key)] == [1, 2, 0]
    with pytest.raises(ValueError):
        order_key({"list_id": 3, "mean_logp": None, "first_sample": 3})
