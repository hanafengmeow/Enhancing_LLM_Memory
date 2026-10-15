"""The one margin formula of the label and steer stages (authorship/metrics/margins.py)."""

import math

from elm.authorship.metrics.margins import MARGIN_KEYS, false_means, margins


def test_the_worked_example_of_the_module():
    out = margins([-1, -2], [[-3, -4], [-5]], author_first=[-0.5, -3], own=-2)
    assert out == {"margin_pos1": 3, "margin_all": 2.5, "margin_any_first": 3.5, "own_margin": 1}
    assert false_means([-1, -2, -9], [[-3, -4], [-5]])[:2] == [-4, -4] and math.isnan(false_means([-1, -2, -9], [[-3, -4], [-5]])[2])


def test_positions_without_a_false_name_are_left_out_of_margin_all():
    """A true list longer than every false team: the extra positions have no false mean and do not count."""
    out = margins([-1, -1, -1], [[-2], [-4]])
    assert out["margin_pos1"] == 2 and out["margin_all"] == 2


def test_missing_inputs_give_nan_and_never_a_partial_margin():
    """No false team (or no true list): every key NaN, own_margin included (the label stage's rule; the steer
    copy used to give own_margin a number here). No author_first rows or no own name: only that key is NaN."""
    for out in (margins([-1], [], own=-2), margins([], [[-1]], own=-2)):
        assert set(out) == set(MARGIN_KEYS) and all(math.isnan(v) for v in out.values())
    out = margins([-1], [[-2]])
    assert out["margin_pos1"] == 1 and math.isnan(out["margin_any_first"]) and math.isnan(out["own_margin"])
