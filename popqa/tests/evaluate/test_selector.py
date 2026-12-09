"""selector.py: the order-free selector's worked example, the tie rule, a split candidate and no option."""

import pytest

from popqa.evaluate.selector import forward_pick


def cands(*scores):
    return [{"candidate": i, "forward_sum": s, "forward_mean": m} for i, (s, m) in enumerate(scores)]


def test_the_worked_example_picks_paris_by_whole_score():
    """Candidates 0 Paris (-0.2), 1 Lyon (-3.1), 2 "It is Lyon, France" (-2.5): Paris's best -0.2 beats Lyon's -2.5."""
    opts = [{"option": 0, "text": "Paris", "candidates": [0]}, {"option": 1, "text": "Lyon", "candidates": [1, 2]}]
    c = cands((-0.2, -0.2), (-3.1, -1.5), (-2.5, -0.1))
    assert forward_pick(opts, c, "forward_sum")["text"] == "Paris"
    assert forward_pick(opts, c, "forward_mean")["text"] == "Lyon"        # its best per-token score is candidate 2's


def test_a_tie_goes_to_the_option_listed_first_and_a_split_candidate_scores_each_option():
    """One candidate "Rodgers; Hart" split into two answers gives both options its score: the first listed wins."""
    opts = [{"option": 0, "text": "Rodgers", "candidates": [0]}, {"option": 1, "text": "Hart", "candidates": [0, 1]}]
    assert forward_pick(opts, cands((-1.0, -0.5), (-4.0, -2.0)), "forward_sum")["option"] == 0


def test_no_option_no_pick_and_an_unknown_score_is_refused():
    assert forward_pick([], [], "forward_sum") is None
    with pytest.raises(ValueError):
        forward_pick([], [], "forward_max")
