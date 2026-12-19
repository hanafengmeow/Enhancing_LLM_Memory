"""B3: the add and delete rules, a second action space with its own tables and keys (never columns of the replace
matrix). The fixture papers are described at the top of test_indicators.py."""

import math

import numpy as np
import pytest

from experimental.selector_v3b import adapter, contract, fixtures, sources
from experimental.selector_v3b.rules import actions as rule_actions
from experimental.selector_v3b.rules import indicators as rules

SETTINGS = sources.load_config()["b3"]


def item_of(paper_id: str) -> dict:
    row = next(r for r in fixtures.bundle_rows() if r["paper_id"] == paper_id)
    return adapter.item_from_v2_bundle(row, fixtures.split(), **fixtures.VIEW)[0]


def candidate(item: dict, candidate_id: int) -> dict:
    return next(c for c in item["candidates"] if c["candidate_id"] == candidate_id)


def set_a(cand: dict, score: float) -> None:
    """Another A score for a candidate, with its No log probability moved so that the readout stays consistent."""
    cand["a_score"], cand["a_l_no"] = score, cand["a_l_yes"] - score


def test_add_marks_at_most_one_new_name_per_level_the_most_frequent_that_passes():
    item = item_of("p-basic")
    keys, matrix, names, report = rule_actions.add_indicators(item, SETTINGS)
    assert names == ("rule_add0", "rule_add6")
    # one row per non-incumbent, in pool order: A. Lee (3, 0.5), Dee Roe (4, 2.5), Eve Fox (1, -1.0), Fay Orr (2, 3.0)
    assert [k["candidate_id"] for k in keys] == [3, 4, 5, 6]
    assert all(tuple(k[f] for f in contract.ITEM_KEY) == contract.item_key(item) for k in keys)
    assert all(set(k) == set(contract.ITEM_KEY) | {"candidate_id"} for k in keys)
    # level 0: frequency >= 2 and A > 0 leaves A. Lee, Dee Roe, Fay Orr; the most frequent is Dee Roe. Level 6: none.
    assert matrix.tolist() == [[0, 0], [1, 0], [0, 0], [0, 0]]
    assert all(r["state"] == contract.MEASURED for r in report)
    set_a(candidate(item, 6), 7.0)
    _, matrix, _, _ = rule_actions.add_indicators(item, SETTINGS)
    assert matrix.tolist() == [[0, 0], [1, 0], [0, 0], [0, 1]]        # Fay Orr alone passes level 6


def test_add_breaks_a_frequency_tie_by_the_earlier_option_and_needs_a_strictly_higher_a():
    item = item_of("p-ties")                 # Kai Lund (2, 0.25) and Lia Chen (2, 1.0) tie; Max Ito is too rare
    keys, matrix, _, _ = rule_actions.add_indicators(item, SETTINGS)
    assert [k["candidate_id"] for k in keys] == [3, 4, 5] and matrix[:, 0].tolist() == [1, 0, 0]
    none = item_of("p-none")                 # Ned Ash (2, A 0.0): 0.0 is not above level 0; Oli Roy has one start
    keys, matrix, _, _ = rule_actions.add_indicators(none, SETTINGS)
    assert [k["candidate_id"] for k in keys] == [1, 2] and matrix.tolist() == [[0, 0], [0, 0]]


def test_delete_marks_an_incumbent_written_once_with_a_low_a():
    item = item_of("p-basic")
    keys, matrix, names, report = rule_actions.delete_indicators(item, SETTINGS)
    assert names == ("rule_delete0", "rule_delete6")
    # one row per incumbent that is in the pool: slot 0 Ann Lee (5, 1.5), slot 1 Bob Kay (1, -2.0)
    assert [k["incumbent_slot"] for k in keys] == [0, 1]
    assert all(set(k) == set(contract.ITEM_KEY) | {"incumbent_slot"} for k in keys)
    assert matrix.tolist() == [[0, 0], [1, 0]]                        # -2.0 < 0 but not < -6
    assert all(r["n_unmatched_slots"] == 1 for r in report)           # Cy Poe: counted, no row
    set_a(candidate(item, 2), -6.5)
    assert rule_actions.delete_indicators(item, SETTINGS)[1].tolist() == [[0, 0], [1, 1]]
    candidate(item, 2).update(frequency=2, support_starts=[0, 1])     # written twice: never deleted
    assert rule_actions.delete_indicators(item, SETTINGS)[1].tolist() == [[0, 0], [0, 0]]


def test_an_empty_pool_gives_empty_tables():
    item = item_of("p-empty")
    for function in (rule_actions.add_indicators, rule_actions.delete_indicators):
        keys, matrix, names, _ = function(item, SETTINGS)
        assert keys == [] and matrix.shape == (0, len(names))


def test_a_missing_a_score_is_unavailable_not_zero():
    item = item_of("p-basic")
    candidate(item, 4)["a_score"] = None      # Dee Roe is frequent enough to be the added name: the choice is unknown
    _, matrix, _, report = rule_actions.add_indicators(item, SETTINGS)
    assert np.isnan(matrix).all()
    assert all(r["state"] == contract.UNAVAILABLE and "a_score" in r["reason"] for r in report)
    item = item_of("p-basic")
    candidate(item, 5)["a_score"] = None      # Eve Fox has one start: below the add frequency, her A is not read
    assert rule_actions.add_indicators(item, SETTINGS)[1].tolist() == [[0, 0], [1, 0], [0, 0], [0, 0]]
    candidate(item, 2)["a_score"] = None      # the incumbent Bob Kay
    _, matrix, _, report = rule_actions.delete_indicators(item, SETTINGS)
    assert matrix[0].tolist() == [0, 0] and all(math.isnan(v) for v in matrix[1])
    assert all(r["n_unavailable"] == 1 and r["state"] == contract.MEASURED for r in report)


def test_add_and_delete_are_never_columns_of_the_replace_matrix():
    item = item_of("p-basic")
    _, replace_names, _ = rules.pair_indicators(item, rules.zip_pairs(item), SETTINGS)
    add_keys, _, add_names, _ = rule_actions.add_indicators(item, SETTINGS)
    delete_keys, _, delete_names, _ = rule_actions.delete_indicators(item, SETTINGS)
    assert not set(replace_names) & (set(add_names) | set(delete_names)) and not set(add_names) & set(delete_names)
    assert all("incumbent_slot" not in k for k in add_keys) and all("candidate_id" not in k for k in delete_keys)
    contract.check_feature_names(add_names + delete_names)
    assert set(rule_actions.historical_controls(SETTINGS)) == {"rule_add0", "rule_add6", "rule_delete0", "rule_delete6"}


def test_a_labelled_item_and_a_missing_setting_are_refused():
    item = item_of("p-basic")
    with pytest.raises(contract.ContractError, match="gold"):
        rule_actions.add_indicators({**item, "gold": ["Ann Lee"]}, SETTINGS)
    with pytest.raises(contract.ContractError, match="add_min_frequency"):
        rule_actions.add_indicators(item, {k: v for k, v in SETTINGS.items() if k != "add_min_frequency"})
    with pytest.raises(contract.ContractError, match="delete_frequency"):
        rule_actions.delete_indicators(item, {k: v for k, v in SETTINGS.items() if k != "delete_frequency"})
