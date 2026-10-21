"""The one margin formula of the label and steer stages (authorship/metrics/margins.py)."""

import math

from elm.authorship.metrics.margins import MARGIN_KEYS, false_means, margins, split_candidate_logps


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


def test_split_candidate_logps_reads_the_lists_by_index():
    """The gap stage's numbering (0 the true list, 1.. the false teams, -1 the own first name): the false teams in
    index order, an empty one left out; the module's worked example comes out of the same lists."""
    lists = {2: [-5.0], 0: [-1.0, -2.0], -1: [-2.0], 1: [-3.0, -4.0], 3: []}
    true, false, own = split_candidate_logps(lists, 0, -1)
    assert true == [-1.0, -2.0] and false == [[-3.0, -4.0], [-5.0]] and own == -2.0
    assert margins(true, false, [-0.5], own) == {"margin_pos1": 3.0, "margin_all": 2.5, "margin_any_first": 3.5, "own_margin": 1.0}
    assert split_candidate_logps({}, 0, -1) == ([], [], None)
    assert split_candidate_logps({0: [-1.0], 1: [], -1: []}, 0, -1) == ([-1.0], [], None)      # no scored false team: all NaN
    assert all(math.isnan(v) for v in margins(*split_candidate_logps({0: [-1.0], 1: []}, 0, -1)[:2]).values())
