"""picks.py, the design's worked example: by probability the highest mean letter probability over the orders, by
generation the most votes; ties to the option higher in the rule's order; no letter, no pick by generation; one list
is its own pick, no list no pick."""

import pytest

from gen_select.select.picks import pick_of


def _row(order, shown, probs, letter):
    return {"order": order, "letters": list("ABC"), "shown": shown, "letter_probs": dict(zip("ABC", probs)),
            "generated_letter": letter}


ROWS = [_row(0, [7, 2, 5], [0.6, 0.3, 0.1], "B"),          # 7 at A, 2 at B, 5 at C
        _row(1, [2, 5, 7], [0.2, 0.3, 0.5], "A"),
        _row(2, [5, 7, 2], [0.2, 0.4, 0.4], "C")]


def test_the_worked_example():
    p = pick_of([7, 2, 5], ROWS)
    assert p["asked"] and p["mean_prob"] == pytest.approx([0.5, 0.3, 0.2]) and p["votes"] == [0, 3, 0]
    assert (p["pick_prob"], p["pick_gen"]) == (7, 2)


def test_ties_go_to_the_option_higher_in_the_rules_order_and_no_letter_gives_no_pick():
    flat = [{**r, "letter_probs": dict(zip("ABC", [1 / 3] * 3)), "generated_letter": None} for r in ROWS]
    p = pick_of([7, 2, 5], flat)
    assert (p["pick_prob"], p["pick_gen"]) == (7, None)


def test_a_tie_of_votes_goes_to_the_option_higher_in_the_rules_order():
    votes = [{**ROWS[0], "generated_letter": "B"}, {**ROWS[1], "generated_letter": "C"},     # 2 once, 7 once
             {**ROWS[2], "generated_letter": None}]
    assert pick_of([7, 2, 5], votes)["votes"] == [1, 1, 0] and pick_of([7, 2, 5], votes)["pick_gen"] == 7


def test_one_list_is_its_own_pick_and_no_list_no_pick():
    assert pick_of([4], [])["pick_prob"] == pick_of([4], [])["pick_gen"] == 4 and not pick_of([4], [])["asked"]
    assert pick_of([], [])["pick_prob"] is None
    with pytest.raises(ValueError):
        pick_of([7, 2, 5], ROWS[:2])                       # an order missing
