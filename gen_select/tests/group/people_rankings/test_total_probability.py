"""People rule C: the people whose answers the model finds most probable first (one probable answer outweighs many
improbable ones); equal: the person written first; a person without log p is refused."""

import math

import pytest

from gen_select.group.people_rankings import PEOPLE_RANKINGS
from gen_select.group.people_rankings.total_probability import NAME, order_key
from gen_select.group.rankings.total_probability import score


def test_the_worked_example_three_probable_answers_outrank_forty_improbable_ones():
    few = score([{"token_ids": [i], "token_logp": [x], "end_logp": None} for i, x in enumerate((-12.0, -15.0, -20.0))])
    many = score([{"token_ids": [100 + i], "token_logp": [-30.0], "end_logp": None} for i in range(40)])
    assert few == pytest.approx(-11.95, abs=0.005) and many == pytest.approx(-30.0 + math.log(40))
    people = [{"person": 0, "total_logp": many, "n_answers": 40}, {"person": 1, "total_logp": few, "n_answers": 3},
              {"person": 2, "total_logp": few, "n_answers": 3}]
    assert PEOPLE_RANKINGS[NAME] is order_key
    assert [p["person"] for p in sorted(people, key=order_key)] == [1, 2, 0]      # rule A would put person 0 first


def test_a_person_without_log_p_is_refused():
    with pytest.raises(ValueError):
        order_key({"person": 0, "total_logp": None})
