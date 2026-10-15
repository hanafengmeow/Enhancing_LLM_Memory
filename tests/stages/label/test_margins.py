"""The fast-score margins of one paper from candidate rows (elm.stages.label.margins): the rows read here, the
formula of authorship/metrics/margins (one owner), and the number of false lists behind them."""

import math

import pytest

from elm.authorship.metrics.margins import margins
from elm.stages.label.margins import NO_MARGINS, paper_margins
from elm.stages.label.results import MARGIN_COLUMNS


def test_margins_on_hand_made_candidates(toy):
    rows = toy.gap_rows("p", [-1.0, -2.0, -3.0], [[-3.0, -2.0, -3.0], [-5.0, -4.0, -3.0], [-4.0, -3.0, -3.0]],
                        own=[-0.5], author_first=[[-1.0], [-0.8], [-2.5]])
    m = paper_margins(rows)
    assert tuple(m) == MARGIN_COLUMNS and tuple(NO_MARGINS) == MARGIN_COLUMNS
    assert m["margin_pos1"] == pytest.approx(3.0)                 # -1 - mean(-3, -5, -4)
    assert m["margin_all"] == pytest.approx((3.0 + 1.0 + 0.0) / 3)
    assert m["margin_any_first"] == pytest.approx(-0.8 + 4.0)     # the best single true author as first name
    assert m["own_margin"] == pytest.approx(-0.5)                 # the own first name is likelier
    assert m["n_false_lists"] == 3
    # the one formula (DUP-I1): the same numbers as authorship/metrics/margins on the parsed values
    shared = margins([-1.0, -2.0, -3.0], [[-3.0, -2.0, -3.0], [-5.0, -4.0, -3.0], [-4.0, -3.0, -3.0]], [-1.0, -0.8, -2.5], -0.5)
    assert {k: m[k] for k in shared} == shared


def test_margins_use_the_positions_the_false_teams_have():
    rows = [{"paper_id": "p", "candidate_index": 0, "per_name_logp": [-1.0, -1.0, -1.0]},
            {"paper_id": "p", "candidate_index": 1, "per_name_logp": [-2.0, -3.0]},
            {"paper_id": "p", "candidate_index": 2, "per_name_logp": [-4.0]}]
    m = paper_margins(rows)
    assert m["margin_pos1"] == pytest.approx(2.0) and m["margin_all"] == pytest.approx((2.0 + 2.0) / 2)   # position 3 has no false value
    assert math.isnan(m["margin_any_first"]) and math.isnan(m["own_margin"]) and m["n_false_lists"] == 2


def test_margins_are_nan_without_the_true_list_or_without_false_teams(toy):
    for rows, n_false in (([], 0), (toy.gap_rows("p", [-2.0], []), 0),
                          ([{"paper_id": "p", "candidate_index": 1, "per_name_logp": [-2.0]}], 1),
                          ([{"paper_id": "p", "candidate_index": 0, "per_name_logp": []},
                            {"paper_id": "p", "candidate_index": 1, "per_name_logp": [-1.0]}], 1),
                          ([{"paper_id": "p", "candidate_index": 0, "per_name_logp": [-1.0]},     # an empty false list is no team
                            {"paper_id": "p", "candidate_index": 1, "per_name_logp": []}], 0)):
        m = paper_margins(rows)
        assert all(math.isnan(m[k]) for k in MARGIN_COLUMNS if k != "n_false_lists") and m["n_false_lists"] == n_false
