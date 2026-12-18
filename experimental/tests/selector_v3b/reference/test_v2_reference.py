"""B0: the pinned copy of the V2 reference (pair membership and the 22 + 19 + 17 columns) against what the V2 source
computed for the synthetic papers (golden_v2_reference.json), and against the source itself when it is on this
machine."""

import json
from pathlib import Path

import numpy as np
import pytest

from experimental.selector_v3b import adapter, contract, fixtures, sources
from experimental.selector_v3b.reference import v2_reference, v2_source
from experimental.selector_v3b.rules import indicators as rules

GOLDEN = json.loads((Path(__file__).parent / "golden_v2_reference.json").read_text())
V2 = sources.load_config()["v2"]


def items() -> list[dict]:
    return [adapter.item_from_v2_bundle(r, fixtures.split(), **fixtures.VIEW)[0] for r in fixtures.bundle_rows()]


def pairs_of(item: dict) -> list[dict]:
    return v2_reference.pairs(item, V2["max_challengers"], V2["allow_equal_frequency"])


def test_the_golden_file_was_made_by_the_pinned_source_with_the_settings_membership():
    assert (GOLDEN["source_commit"], GOLDEN["source_sha256"]) == (V2["source_commit"], V2["source_sha256"])
    assert (GOLDEN["max_challengers"], GOLDEN["allow_equal_frequency"]) == (10, True)


def test_the_three_controls_are_nested_and_have_22_41_and_58_columns():
    sets = v2_reference.FEATURE_SETS
    assert {k: len(v) for k, v in sets.items()} == V2["feature_sets"] == {
        "freq_a": 22, "freq_a_path": 41, "freq_a_path_span": 58}
    assert sets["freq_a_path"][:22] == sets["freq_a"] and sets["freq_a_path_span"][:41] == sets["freq_a_path"]
    assert (len(v2_reference.BASE), len(v2_reference.PATH), len(v2_reference.SPAN)) == (22, 19, 17)
    for names in sets.values():
        contract.check_feature_names(names)


def test_pair_membership_is_the_sources_in_its_order():
    for item, want in zip(items(), GOLDEN["pairs"]):
        got = pairs_of(item)
        contract.check_pairs(got, item)
        assert [[p["item_id"], p["incumbent_slot"], p["old_candidate_id"], p["candidate_id"]] for p in got] == want


def test_membership_by_hand_top_ten_at_least_as_frequent_ordered_by_frequency_path_a_and_id():
    basic, _, ties, none, many = items()
    assert [(p["incumbent_slot"], p["candidate_id"]) for p in pairs_of(basic)] == [(1, 4), (1, 3), (1, 6), (1, 5)]
    # p-ties: both incumbents have frequency 2; Lia Chen and Kai Lund tie them and stay (same frequency and path
    # probability sum, so the higher A, Lia Chen's 1.0, comes first); Max Ito (1) is rarer and is no challenger
    assert [(p["incumbent_slot"], p["candidate_id"]) for p in pairs_of(ties)] == [(0, 4), (0, 3), (1, 4), (1, 3)]
    assert pairs_of(none) == []                                           # no incumbent, nothing to replace
    assert len(pairs_of(many)) == 10 and len(many["candidates"]) == 13    # twelve challengers, the top ten kept
    strict = v2_reference.pairs(ties, 10, False)
    assert strict == []                                                   # strictly more frequent: none


@pytest.mark.parametrize("feature_set", ["freq_a", "freq_a_path", "freq_a_path_span"])
def test_every_value_is_the_sources(feature_set):
    its = items()
    X, names, keys = v2_reference.matrix(its, [pairs_of(i) for i in its], feature_set)
    want = GOLDEN["matrices"][feature_set]
    assert list(names) == want["names"]
    assert X.shape == (18, V2["feature_sets"][feature_set]) and len(keys) == len(set(keys)) == 18
    np.testing.assert_array_equal(X, np.asarray(want["X"], dtype=np.float64))


def test_a_missing_span_is_zero_filled_as_v2_did_and_counted():
    basic = items()[0]
    pairs = pairs_of(basic)
    X, names, _ = v2_reference.matrix([basic], [pairs], "freq_a_path_span")
    eve = [p["candidate_id"] for p in pairs].index(5)                    # Eve Fox: no span aligned
    cols = [names.index(n) for n in ("new_has_span", "new_span_logp_mean_max", "new_span_first_tok_logp_max")]
    assert X[eve, cols].tolist() == [0.0, 0.0, 0.0]
    filled = v2_reference.zero_filled([basic], [pairs], "freq_a_path_span")
    assert filled.shape == X.shape and filled.dtype == bool
    assert filled[eve, names.index("new_span_logp_mean_max")] and not filled[eve, names.index("old_span_logp_mean_max")]
    assert not filled[:, :41].any()                                      # the base and path columns had every value
    assert int(filled.sum()) == 8      # the new_ span values of Eve Fox's one pair, the z-score and the differences


def test_no_pairs_give_an_empty_matrix_with_the_full_header():
    X, names, keys = v2_reference.matrix([], [], "freq_a_path_span")
    assert X.shape == (0, 58) and len(names) == 58 and keys == []


def test_an_unknown_feature_set_or_a_pair_of_another_item_is_refused():
    basic, _, ties, *_ = items()
    with pytest.raises(ValueError, match="feature set"):
        v2_reference.matrix([basic], [pairs_of(basic)], "everything")
    with pytest.raises(contract.ContractError):
        v2_reference.matrix([basic], [pairs_of(ties)], "freq_a")


def test_the_copy_is_the_source_when_the_source_is_here():
    usable, reason = v2_source.state()
    if not usable:
        pytest.skip(reason)
    live = v2_source.run(fixtures.bundle_rows())
    assert live["pairs"] == GOLDEN["pairs"] and live["zip_pairs"] == GOLDEN["zip_pairs"]
    assert live["matrices"] == GOLDEN["matrices"]


def test_the_historical_zip_pairing_of_b3_is_the_sources():
    """rules.zip_pairs (B3) against V2's proposals.all_zip_pairs, from the same golden file."""
    assert [len(z) for z in GOLDEN["zip_pairs"]] == [2, 0, 2, 0, 1]
    for item, want in zip(items(), GOLDEN["zip_pairs"]):
        got = rules.zip_pairs(item)
        contract.check_pairs(got, item)
        assert [[p["incumbent_slot"], p["old_candidate_id"], p["candidate_id"]] for p in got] == want


def test_the_reference_refuses_a_pool_without_a_for_every_candidate():
    basic = items()[0]
    basic["candidates"][3]["a_score"] = None
    with pytest.raises(contract.ContractError, match="needs A"):
        pairs_of(basic)


def test_a_test_part_item_is_refused_by_the_reference_too():
    """Review finding: pairs() and matrix() did not check the item."""
    basic = items()[0]
    good = pairs_of(basic)
    basic["part"] = "test"
    with pytest.raises(contract.TestAccessError):
        pairs_of(basic)
    with pytest.raises(contract.TestAccessError):
        v2_reference.matrix([basic], [good], "freq_a")
