"""B3: the historical replacement rules as 0/1 indicators, each with a hand-worked example from the fixture papers.

p-basic (K 8): Greedy "Ann Lee; Bob Kay; Cy Poe"; pool 1 Ann Lee (frequency 5, A 1.5), 2 Bob Kay (1, -2.0),
3 A. Lee (3, 0.5), 4 Dee Roe (4, 2.5), 5 Eve Fox (1, -1.0), 6 Fay Orr (2, 3.0); Cy Poe is not in the pool.
p-ties (K 16): Greedy "Ian Moss; Jo Park"; pool 1 Ian Moss (2, 0.25), 2 Jo Park (2, -0.75), 3 Kai Lund (2, 0.25),
4 Lia Chen (2, 1.0), 5 Max Ito (1, 4.0).
"""

import copy
import math

import numpy as np
import pytest

from experimental.selector_v3b import adapter, contract, fixtures, sources
from experimental.selector_v3b.rules import indicators as rules

SETTINGS = sources.load_config()["b3"]
B_RATES = {1: 0.5, 2: 0.25, 3: 0.75, 4: 0.5, 5: 0.0, 6: 1.0}


def item_of(paper_id: str) -> dict:
    row = next(r for r in fixtures.bundle_rows() if r["paper_id"] == paper_id)
    return adapter.item_from_v2_bundle(row, fixtures.split(), **fixtures.VIEW)[0]


def pair(item: dict, slot: int, candidate_id: int) -> dict:
    return {**{k: item[k] for k in contract.ITEM_KEY}, "incumbent_slot": slot, "candidate_id": candidate_id}


def candidate(item: dict, candidate_id: int) -> dict:
    return next(c for c in item["candidates"] if c["candidate_id"] == candidate_id)


def table(item: dict, pairs: list[dict], settings: dict = SETTINGS, b_rates=None) -> list[dict]:
    matrix, names, _ = rules.pair_indicators(item, pairs, settings, b_rates)
    assert matrix.shape == (len(pairs), len(names))
    return [dict(zip(names, row)) for row in matrix.tolist()]


# -- the historical pairing ---------------------------------------------------------------------------------------

def test_zip_pairs_pair_rare_incumbents_with_frequent_challengers_once():
    item = item_of("p-basic")
    pairs = rules.zip_pairs(item)
    # incumbents rarest first: Bob Kay (1), Ann Lee (5); challengers most frequent first: Dee Roe (4), A. Lee (3), ...
    assert [(p["incumbent_slot"], p["old_candidate_id"], p["candidate_id"]) for p in pairs] == [(1, 2, 4), (0, 1, 3)]
    assert all(tuple(p[k] for k in contract.ITEM_KEY) == contract.item_key(item) for p in pairs)
    contract.check_pairs(pairs, item)
    # only Dee Roe (4) is strictly more frequent than its incumbent (1); A. Lee (3) is rarer than Ann Lee (5)
    assert [(p["incumbent_slot"], p["candidate_id"]) for p in rules.strict_zip_pairs(item)] == [(1, 4)]


def test_zip_pairs_break_frequency_ties_by_the_later_incumbent_and_the_earlier_challenger():
    item = item_of("p-ties")
    # Ian Moss (option 1) and Jo Park (2) both have frequency 2: the later one, Jo Park, moves first;
    # Kai Lund (3) and Lia Chen (4) both have frequency 2: the earlier one, Kai Lund, comes first
    assert [(p["incumbent_slot"], p["candidate_id"]) for p in rules.zip_pairs(item)] == [(1, 3), (0, 4)]
    assert rules.strict_zip_pairs(item) == []                         # a tie is not a proposal


@pytest.mark.parametrize("paper_id", ["p-empty", "p-none"])
def test_an_empty_pool_or_an_answer_of_no_names_has_no_pair_and_an_empty_matrix(paper_id):
    item = item_of(paper_id)
    assert rules.zip_pairs(item) == []
    matrix, names, report = rules.pair_indicators(item, [], SETTINGS)
    assert matrix.shape == (0, len(names)) and names == rules.names(SETTINGS)
    assert [r["name"] for r in report if r["produced"]] == list(names)


# -- frequency and A rules ----------------------------------------------------------------------------------------

def test_the_a_rules_on_the_fixture_pairs():
    item = item_of("p-basic")
    bob_dee, ann_alee = table(item, rules.zip_pairs(item))
    # Bob Kay (1, -2.0) <- Dee Roe (4, 2.5): more frequent, A higher by 4.5, old negative and new positive,
    # the pool's median A is 1.0 (-2, -1, 0.5, 1.5, 2.5, 3): -2 <= 1.0 < 2.5, frequency 3 more
    expected = {"rule_greedy": 0, "rule_freq": 1, "rule_rgr": 1, "rule_gap2": 1, "rule_gap4": 1, "rule_gap6": 0,
                "rule_gap10": 0, "rule_neg": 1, "rule_cross": 1, "rule_median": 1, "rule_loo": 1}
    assert {k: bob_dee[k] for k in expected} == expected
    # Ann Lee (5, 1.5) <- A. Lee (3, 0.5): rarer and a lower A: no rule replaces
    assert {k: ann_alee[k] for k in expected} == dict.fromkeys(expected, 0)


def test_a_gap_is_met_at_exactly_its_size_and_loo_needs_two_more_starts():
    item = item_of("p-basic")
    candidate(item, 6)["a_score"] = 2.0                 # Bob Kay (-2.0) <- Fay Orr (frequency 2, A 2.0): gap 4.0
    row, = table(item, [pair(item, 1, 6)])
    assert (row["rule_rgr"], row["rule_gap2"], row["rule_gap4"], row["rule_gap6"]) == (1, 1, 1, 0)
    assert row["rule_loo"] == 0                         # only one start more than Bob Kay
    row, = table(item, [pair(item, 1, 3)])              # A. Lee: frequency 3, two more
    assert row["rule_loo"] == 1


def test_neg_cross_and_median_read_the_signs_and_the_pool_median():
    item = item_of("p-ties")
    lia = candidate(item, 4)
    lia["frequency"], lia["support_starts"] = 3, [5, 12, 13]
    # Ian Moss (2, 0.25) <- Lia Chen (3, 1.0): rgr holds; the old A is not negative; pool median of
    # (0.25, -0.75, 0.25, 1.0, 4.0) is 0.25 and 0.25 <= 0.25 < 1.0
    row, = table(item, [pair(item, 0, 4)])
    assert (row["rule_rgr"], row["rule_neg"], row["rule_cross"], row["rule_median"]) == (1, 0, 0, 1)
    lia["a_score"] = -0.5                               # Jo Park (-0.75) <- Lia Chen (-0.5): old negative, new not positive
    row, = table(item, [pair(item, 1, 4)])
    assert (row["rule_rgr"], row["rule_neg"], row["rule_cross"], row["rule_median"]) == (1, 1, 0, 0)


# -- B rules ------------------------------------------------------------------------------------------------------

B_NAMES = ("rule_vote", "rule_both", "rule_either", "rule_only_a", "rule_only_b", "rule_neither")


def test_without_b_rates_every_b_rule_is_nan_and_reported_unavailable_never_zero():
    item = item_of("p-basic")
    matrix, names, report = rules.pair_indicators(item, rules.zip_pairs(item), SETTINGS)
    for name in B_NAMES:
        assert np.isnan(matrix[:, names.index(name)]).all()
        entry = next(r for r in report if r["name"] == name)
        assert entry["state"] == contract.UNAVAILABLE and entry["n_unavailable"] == 2 and "B" in entry["reason"]
    assert next(r for r in report if r["name"] == "rule_rgr")["state"] == contract.MEASURED


def test_the_b_rules_split_the_frequency_proposals_by_who_supports_them():
    item = item_of("p-basic")
    bob_dee, ann_alee = table(item, rules.zip_pairs(item), b_rates=B_RATES)
    # Bob Kay <- Dee Roe: A supports (2.5 > -2.0) and B supports (0.5 > 0.25)
    assert [bob_dee[n] for n in B_NAMES] == [1, 1, 1, 0, 0, 0]
    # Ann Lee <- A. Lee is no frequency proposal: none of the subsets holds it
    assert [ann_alee[n] for n in B_NAMES] == [0, 0, 0, 0, 0, 0]
    row, = table(item, [pair(item, 1, 6)], b_rates={**B_RATES, 6: 0.1})     # A supports, B does not
    assert [row[n] for n in B_NAMES] == [0, 0, 1, 1, 0, 0]
    candidate(item, 6)["a_score"] = -3.0                                    # A does not support (-3 < -2)
    row, = table(item, [pair(item, 1, 6)], b_rates=B_RATES)                 # B supports (1.0 > 0.25)
    assert [row[n] for n in B_NAMES] == [1, 0, 1, 0, 1, 0]
    row, = table(item, [pair(item, 1, 6)], b_rates={**B_RATES, 6: 0.25})    # a B tie is no support
    assert [row[n] for n in B_NAMES] == [0, 0, 0, 0, 0, 1]


def test_a_candidate_without_a_b_rate_makes_only_its_pairs_unavailable():
    item = item_of("p-basic")
    rates = {k: v for k, v in B_RATES.items() if k != 3}
    matrix, names, report = rules.pair_indicators(item, rules.zip_pairs(item), SETTINGS, rates)
    column = matrix[:, names.index("rule_vote")]
    assert column[0] == 1 and math.isnan(column[1])
    entry = next(r for r in report if r["name"] == "rule_vote")
    assert entry["state"] == contract.MEASURED and entry["n_unavailable"] == 1


@pytest.mark.parametrize("bad", [math.nan, -0.1, 1.5])
def test_a_b_rate_that_is_not_a_rate_is_refused(bad):
    item = item_of("p-basic")
    with pytest.raises(contract.ContractError, match="rate"):
        rules.pair_indicators(item, rules.zip_pairs(item), SETTINGS, {**B_RATES, 4: bad})


# -- the tie policy -----------------------------------------------------------------------------------------------

TIE_NAMES = ("rule_tie", "rule_tie_top", "rule_tie_gap6", "rule_tie_top_gap6")


def test_the_tie_policy_compares_equal_frequencies_and_asks_for_a_gap_of_six():
    item = item_of("p-ties")
    jo_kai, ian_lia = table(item, rules.zip_pairs(item))
    # both pairs tie at frequency 2, the pool's highest; the A gaps are 1.0 and 0.75
    assert [jo_kai[n] for n in TIE_NAMES] == [1, 1, 0, 0] and [ian_lia[n] for n in TIE_NAMES] == [1, 1, 0, 0]
    assert (jo_kai["rule_freq"], jo_kai["rule_rgr"]) == (0, 0)        # a tie is never a frequency proposal
    candidate(item, 4)["a_score"] = 6.25                              # Ian Moss (0.25) <- Lia Chen: gap exactly 6
    _, ian_lia = table(item, rules.zip_pairs(item))
    assert [ian_lia[n] for n in TIE_NAMES] == [1, 1, 1, 1]


def test_a_tie_below_the_pools_highest_frequency_is_not_the_top_tie():
    item = item_of("p-basic")
    row, = table(item, [pair(item, 1, 5)])                            # Bob Kay (1) <- Eve Fox (1); Ann Lee has 5
    assert [row[n] for n in TIE_NAMES] == [1, 0, 0, 0]


# -- equal count, probability, top filters ------------------------------------------------------------------------

def test_the_equal_count_controls_reselect_as_many_names_as_greedy_wrote():
    item = item_of("p-basic")
    bob_dee, ann_alee = table(item, rules.zip_pairs(item))
    # Greedy wrote 3 names. Top 3 by A: Fay Orr, Dee Roe, Ann Lee; top 3 by frequency: Ann Lee, Dee Roe, A. Lee.
    assert (bob_dee["rule_equal_a"], bob_dee["rule_equal_freq"]) == (1, 1)       # Dee Roe in, Bob Kay out, twice
    assert (ann_alee["rule_equal_a"], ann_alee["rule_equal_freq"]) == (0, 0)     # Ann Lee stays in both
    row, = table(item, [pair(item, 1, 3)])                                       # A. Lee: in by frequency only
    assert (row["rule_equal_a"], row["rule_equal_freq"]) == (0, 1)


def test_probability_and_the_top_filters():
    item = item_of("p-basic")
    bob_dee, ann_alee = table(item, rules.zip_pairs(item))
    # path probability sums: Dee Roe 0.20 > Bob Kay 0.05; A. Lee 0.15 < Ann Lee 0.25; a pool of 6 is inside any top 30
    assert (bob_dee["rule_prob"], ann_alee["rule_prob"]) == (1, 0)
    for name in ("rule_top_prob30", "rule_top_prob50", "rule_top_freq30", "rule_top_freq50"):
        assert bob_dee[name] == 1 and ann_alee[name] == 1
    small = {**SETTINGS, "top_filter_sizes": [2, 3]}
    # by probability: Ann Lee 0.25, Dee Roe 0.20, A. Lee 0.15, ...; by frequency: Ann Lee 5, Dee Roe 4, A. Lee 3
    bob_dee, ann_alee = table(item, rules.zip_pairs(item), small)
    assert (bob_dee["rule_top_prob2"], ann_alee["rule_top_prob2"], ann_alee["rule_top_prob3"]) == (1, 0, 1)
    assert (bob_dee["rule_top_freq2"], ann_alee["rule_top_freq2"], ann_alee["rule_top_freq3"]) == (1, 0, 1)


# -- unavailable signals ------------------------------------------------------------------------------------------

def test_a_missing_a_score_is_nan_in_every_rule_that_reads_it_and_nowhere_else():
    item = item_of("p-basic")
    candidate(item, 4)["a_score"] = None
    matrix, names, report = rules.pair_indicators(item, rules.zip_pairs(item), SETTINGS)
    bob_dee, ann_alee = (dict(zip(names, row)) for row in matrix.tolist())
    for name in ("rule_rgr", "rule_gap2", "rule_neg", "rule_cross", "rule_loo", "rule_tie_gap6"):
        assert math.isnan(bob_dee[name]) and ann_alee[name] == 0, name
    for name in ("rule_median", "rule_equal_a"):                     # pool statistics: no pair of the item has them
        assert math.isnan(bob_dee[name]) and math.isnan(ann_alee[name]), name
    assert (bob_dee["rule_freq"], bob_dee["rule_tie"], bob_dee["rule_equal_freq"], bob_dee["rule_prob"]) == (1, 0, 1, 1)
    entry = next(r for r in report if r["name"] == "rule_median")
    assert entry["state"] == contract.UNAVAILABLE and entry["n_unavailable"] == 2 and "a_score" in entry["reason"]


def test_a_missing_path_probability_is_nan_in_the_probability_rules_only():
    item = item_of("p-basic")
    candidate(item, 3).update(has_path=0, path_prob_sum=None)
    bob_dee, ann_alee = table(item, rules.zip_pairs(item))
    assert bob_dee["rule_prob"] == 1 and math.isnan(ann_alee["rule_prob"])
    assert math.isnan(bob_dee["rule_top_prob30"]) and math.isnan(ann_alee["rule_top_prob30"])   # a pool ranking
    assert (bob_dee["rule_top_freq30"], bob_dee["rule_rgr"]) == (1, 1)


# -- the tuned cut-offs -------------------------------------------------------------------------------------------

def test_a_cut_off_without_a_value_is_no_column_and_is_reported_unavailable():
    item = item_of("p-basic")
    _, names, report = rules.pair_indicators(item, rules.zip_pairs(item), SETTINGS)
    assert SETTINGS["a_cutoff"] is None and SETTINGS["freq_cutoff"] is None
    assert "rule_a_cutoff" not in names and "rule_freq_cutoff" not in names
    for name in ("rule_a_cutoff", "rule_freq_cutoff"):
        entry = next(r for r in report if r["name"] == name)
        assert (entry["produced"], entry["state"]) == (False, contract.UNAVAILABLE) and "no value" in entry["reason"]


def test_a_cut_off_with_a_value_marks_a_challenger_above_it_and_an_incumbent_not_above_it():
    item = item_of("p-basic")
    bob_dee, ann_alee = table(item, rules.zip_pairs(item), {**SETTINGS, "a_cutoff": 1.0, "freq_cutoff": 2})
    assert (bob_dee["rule_a_cutoff"], bob_dee["rule_freq_cutoff"]) == (1, 1)     # 2.5 > 1.0 >= -2.0; 4 > 2 >= 1
    assert (ann_alee["rule_a_cutoff"], ann_alee["rule_freq_cutoff"]) == (0, 0)   # 0.5 is not above 1.0; Ann Lee 5 > 2


# -- what the matrix may hold -------------------------------------------------------------------------------------

def test_the_matrix_holds_indicators_only_under_checked_names():
    item = item_of("p-basic")
    matrix, names, _ = rules.pair_indicators(item, rules.zip_pairs(item), SETTINGS, B_RATES)
    contract.check_feature_names(names)
    assert all(n.startswith("rule_") for n in names)
    assert set(np.unique(matrix).tolist()) <= {0.0, 1.0}
    assert not any("add" in n or "delete" in n for n in names)        # another action space: actions.py


def test_groups_cover_every_name_once_and_the_historical_controls_are_named():
    names = rules.names({**SETTINGS, "a_cutoff": 1.0, "freq_cutoff": 2})
    grouped = rules.groups({**SETTINGS, "a_cutoff": 1.0, "freq_cutoff": 2})
    assert set(grouped) == set(rules.GROUPS) == {
        "b3_frequency", "b3_a_rules", "b3_b_rules", "b3_tie_policy", "b3_equal_count", "b3_probability_top_filter",
        "b3_tuned_cutoffs"}
    assert sorted(n for g in grouped.values() for n in g) == sorted(names)
    controls = rules.historical_controls(SETTINGS)
    assert {"rule_gap2", "rule_gap4", "rule_gap6", "rule_gap10", "rule_tie_gap6", "rule_tie_top_gap6",
            "rule_a_cutoff", "rule_freq_cutoff"} == set(controls)
    assert grouped["b3_tuned_cutoffs"] == ["rule_a_cutoff", "rule_freq_cutoff"]
    assert rules.groups(SETTINGS)["b3_tuned_cutoffs"] == []              # no value: no column


def test_the_inputs_that_need_their_own_checks_are_named_and_not_computed():
    assert set(rules.OPTIONAL_INPUTS) == {"reverse_scoring", "hidden_states", "gen_select_temperatures", "jlens"}
    assert all("provenance and availability check" in why for why in rules.OPTIONAL_INPUTS.values())


def test_duplicate_pairs_a_forbidden_field_and_a_missing_setting_are_refused():
    item = item_of("p-basic")
    with pytest.raises(contract.ContractError, match="duplicate"):
        rules.pair_indicators(item, [pair(item, 1, 4), pair(item, 1, 4)], SETTINGS)
    with pytest.raises(contract.ContractError, match="not in the pool"):
        rules.pair_indicators(item, [pair(item, 2, 4)], SETTINGS)     # Cy Poe has no pool candidate
    labelled = copy.deepcopy(item)
    labelled["gold"] = ["Ann Lee"]
    with pytest.raises(contract.ContractError, match="gold"):
        rules.pair_indicators(labelled, [], SETTINGS)
    with pytest.raises(contract.ContractError, match="citation_bin"):
        rules.zip_pairs({**item, "citation_bin": "9-16"})
    with pytest.raises(contract.ContractError, match="tie_gap"):
        rules.pair_indicators(item, [], {k: v for k, v in SETTINGS.items() if k != "tie_gap"})
