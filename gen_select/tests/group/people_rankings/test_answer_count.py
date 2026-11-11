"""People rule A: the people the most answers name first; equal counts: the person written first."""

from gen_select.group.people_rankings import PEOPLE_RANKINGS
from gen_select.group.people_rankings.answer_count import NAME, order_key

PEOPLE = [{"person": 0, "n_answers": 7}, {"person": 1, "n_answers": 41}, {"person": 2, "n_answers": 7}]


def test_the_worked_example():
    assert PEOPLE_RANKINGS[NAME] is order_key
    assert [p["person"] for p in sorted(PEOPLE, key=order_key)] == [1, 0, 2]
