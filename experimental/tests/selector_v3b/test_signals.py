"""B1: the new inference-time signals. Every value below is worked by hand from fixtures.bundle_rows(); a signal the
input does not hold is NaN, never a zero and never read from a larger K."""

import copy
import math

import numpy as np
import pytest

from experimental.selector_v3b import adapter, contract, fixtures, signals, sources
from experimental.selector_v3b.reference import ledger, v2_reference

CFG = sources.load_config()
B1, V2 = CFG["b1"], CFG["v2"]


def item_of(index: int, strip_starts: bool = False) -> dict:
    row = copy.deepcopy(fixtures.bundle_rows()[index])
    if strip_starts:
        for o in row["options"]:
            del o["support_starts"]
    return adapter.item_from_v2_bundle(row, fixtures.split(), **fixtures.VIEW)[0]


def one_pair(item: dict, slot: int, candidate_id: int) -> dict:
    return {**{k: item[k] for k in contract.ITEM_KEY}, "incumbent_slot": slot, "candidate_id": candidate_id}


def values(item: dict, pair: dict) -> dict:
    X, names, keys, used = signals.pair_matrix([item], [[pair]], B1)
    assert X.shape == (1, len(names)) and keys == [contract.pair_key(pair)]
    return dict(zip(names, X[0].tolist())) | {"_used": used[0]}


def bob_dee() -> dict:           # p-basic, K 8: Bob Kay (frequency 1, starts [0], A -2.0) against Dee Roe (4, [1, 2, 3, 5], 2.5)
    item = item_of(0)
    return values(item, one_pair(item, 1, 4))


def test_the_layout_is_unique_allowed_grouped_and_apart_from_the_v2_columns():
    names, groups = signals.layout(B1)
    contract.check_feature_names(names)
    assert not set(names) & set(v2_reference.FEATURE_SETS["freq_a_path_span"])
    grouped = [n for members in groups.values() for n in members]
    assert sorted(grouped) == sorted(names)                              # every column in exactly one group
    assert set(groups) == {"b1_frequency", "b1_support", "b1_prefix_stability", "b1_pool_shape", "b1_ties",
                           "b1_relative_rank", "b1_margin", "b1_agreement", "b1_a_labels", "b1_path",
                           "b1_span_tokens", "b1_path_vs_span", "b1_length"}
    assert {"old_freq_frac_p25", "new_freq_frac_p50", "d_freq_frac_p25"} <= set(groups["b1_prefix_stability"])


def test_frequency_and_support_across_starts():
    v = bob_dee()
    assert (v["old_freq_count"], v["new_freq_count"], v["d_freq_count"]) == (1.0, 4.0, 3.0)
    assert v["new_freq_mention_share"] == 4 / 16 and v["old_freq_mention_share"] == 1 / 16      # 5+1+3+4+1+2 mentions
    assert (v["old_first_start_frac"], v["new_first_start_frac"], v["d_first_start_frac"]) == (0.0, 1 / 8, 1 / 8)
    assert (v["new_last_start_frac"], v["new_start_spread"]) == (5 / 8, 4 / 8)
    assert v["new_mean_start_frac"] == pytest.approx((11 / 4) / 8)
    assert (v["old_late_start_share"], v["new_late_start_share"]) == (0.0, 1 / 4)             # starts at 4 or later


def test_prefix_stability_reads_only_the_first_starts_of_the_views_own_k():
    v = bob_dee()                                             # shares 0.25 and 0.5 of K 8: the first 2 and 4 starts
    assert (v["old_freq_frac_p25"], v["new_freq_frac_p25"], v["d_freq_frac_p25"]) == (1 / 2, 1 / 2, 0.0)
    assert (v["old_freq_frac_p50"], v["new_freq_frac_p50"], v["d_freq_frac_p50"]) == (1 / 4, 3 / 4, 1 / 2)
    assert v["prefix_lead_flips"] == 1.0       # tied after 2 starts, ahead after 4 and at K: one prefix disagrees with K
    assert v["_used"] == 5                                    # the largest start index any signal of the row read
    ledger.check_prefix([v["_used"]], 8)


def test_pool_shape_ties_ranks_margins_and_agreement():
    v = bob_dee()
    shares = [f / 16 for f in (5, 1, 3, 4, 1, 2)]
    assert v["pool_freq_hhi"] == pytest.approx(56 / 256)
    assert v["pool_freq_entropy"] == pytest.approx(-sum(p * math.log(p) for p in shares) / math.log(6))
    assert (v["pool_top_freq_frac"], v["pool_n_top_tied"], v["pool_singleton_frac"]) == (5 / 8, 1.0, 2 / 6)
    assert (v["old_n_freq_tied"], v["new_n_freq_tied"], v["pair_freq_tie"], v["new_is_sole_top"]) == (1.0, 0.0, 0.0, 0.0)
    assert (v["old_freq_level_rank"], v["new_freq_level_rank"]) == (1.0, 1 / 4)       # levels 5, 4, 3, 2, 1
    assert (v["new_freq_rank_in_challengers"], v["new_a_rank_in_challengers"]) == (0.0, 1 / 3)   # Fay Orr's A is higher
    assert v["old_a_rank_in_incumbents"] == 1.0                                       # Ann Lee's A is higher
    assert (v["old_freq_gap_to_top"], v["new_freq_gap_to_top"]) == (4 / 8, 1 / 8)
    assert (v["old_a_gap_to_top"], v["new_a_gap_to_top"], v["new_a_gap_to_next"]) == (5.0, 0.5, 1.0)
    assert (v["old_a_minus_pool_median"], v["new_a_minus_pool_median"]) == (-3.0, 1.5)
    assert (v["new_a_minus_best_incumbent_a"], v["new_a_minus_worst_incumbent_a"]) == (1.0, 4.5)
    assert (v["freq_a_direction"], v["new_tops_challengers_in_both"]) == (1.0, 0.0)
    assert -1.0 <= v["pool_freq_a_rank_corr"] <= 1.0


def test_both_label_log_probabilities_the_mass_and_their_differences():
    item = item_of(0)
    v = values(item, one_pair(item, 1, 4))
    old, new = item["candidates"][1], item["candidates"][3]
    assert (v["old_a_l_yes"], v["new_a_l_yes"]) == (old["a_l_yes"], new["a_l_yes"])
    assert v["d_a_l_no"] == new["a_l_no"] - old["a_l_no"] and v["d_a_label_mass"] == 0.0
    assert v["d_a_l_yes"] - v["d_a_l_no"] == pytest.approx(4.5)          # the A log ratio's difference, 2.5 - (-2.0)


def test_path_span_and_length_signals():
    item = item_of(0)
    v = values(item, one_pair(item, 1, 4))
    old, new = item["candidates"][1], item["candidates"][3]
    assert v["d_path_fmean_mean"] == pytest.approx(new["path_fmean_mean"] - old["path_fmean_mean"])
    assert v["new_start_logp_max"] == -1.0 and v["old_start_rank_mean"] == 1.0
    assert v["new_span_logp_mean_avg"] == new["span_logp_mean_avg"]
    assert v["new_span_first_minus_mean"] == pytest.approx(new["span_first_tok_logp_max"] - new["span_logp_mean_max"])
    assert v["d_span_minus_path_fmean"] == pytest.approx(new["span_minus_path_fmean"] - old["span_minus_path_fmean"])
    assert (v["old_n_chars"], v["new_n_chars"], v["d_n_words"]) == (7.0, 7.0, 0.0)
    initial = values(item, one_pair(item, 1, 3))                         # the challenger "A. Lee"
    assert (initial["new_has_initial"], initial["old_has_initial"], initial["new_n_chars"]) == (1.0, 0.0, 6.0)


def test_a_span_that_is_not_there_is_nan_and_makes_its_differences_nan():
    item = item_of(0)
    v = values(item, one_pair(item, 1, 5))                               # Eve Fox: no span aligned
    for name in ("new_span_logp_mean_avg", "d_span_logp_mean_avg", "d_span_logp_min_max", "d_span_cov_frac",
                 "d_span_minus_path_fmean", "new_span_first_minus_mean"):
        assert math.isnan(v[name]), name
    assert v["old_span_logp_mean_avg"] == item["candidates"][1]["span_logp_mean_avg"]
    assert v["new_path_fsum_max"] == -25.0                               # its path signals are measured


def test_a_field_the_input_never_holds_is_a_nan_column_not_a_zero():
    v = bob_dee()
    assert math.isnan(v["old_span_token_count"]) and math.isnan(v["new_span_token_count"])


def test_without_supporting_starts_the_support_and_prefix_groups_are_nan_and_nothing_else_changes():
    with_starts, without = bob_dee(), None
    item = item_of(0, strip_starts=True)
    without = values(item, one_pair(item, 1, 4))
    _, groups = signals.layout(B1)
    needs = set(groups["b1_support"]) | set(groups["b1_prefix_stability"])
    assert all(math.isnan(without[n]) for n in needs)
    assert without["_used"] is None
    for name, value in with_starts.items():
        if name not in needs and name != "_used" and not math.isnan(value):
            assert without[name] == value, name


def test_a_k8_view_never_reads_a_start_of_a_larger_k():
    row = copy.deepcopy(fixtures.bundle_rows()[0])
    row["options"][3]["support_starts"] = [1, 2, 3, 9]                   # start 9 exists only in a K16 or K32 pool
    with pytest.raises(contract.ContractError, match="future start"):
        adapter.item_from_v2_bundle(row, fixtures.split(), **fixtures.VIEW)
    item = item_of(0)
    item["candidates"][3]["support_starts"] = [1, 2, 3, 9]
    with pytest.raises(contract.ContractError, match="future start"):
        signals.pair_matrix([item], [[one_pair(item, 1, 4)]], B1)


def test_the_matrix_follows_the_v2_pairs_row_for_row_and_passes_the_ledger():
    items = [item_of(i) for i in range(5)]
    pairs = [v2_reference.pairs(i, V2["max_challengers"], V2["allow_equal_frequency"]) for i in items]
    X, names, keys, used = signals.pair_matrix(items, pairs, B1)
    _, _, v2_keys = v2_reference.matrix(items, pairs, "freq_a_path_span")
    assert keys == v2_keys and X.shape == (18, len(names)) and len(used) == 18
    assert not np.isinf(X).any()
    _, groups = signals.layout(B1)
    report = ledger.column_report(X, names, requested=names, groups=groups)
    by = {r["feature"]: r for r in report}
    assert (by["old_span_token_count"]["status"], by["old_span_token_count"]["reason"]) == ("dropped", "no value computed")
    assert by["new_span_logp_mean_avg"]["n_missing"] == 1 and by["new_freq_count"]["status"] == "fitted"


def test_empty_pools_and_no_pairs_give_an_empty_matrix_with_the_header():
    items = [item_of(1), item_of(3)]
    X, names, keys, used = signals.pair_matrix(items, [[], []], B1)
    assert X.shape == (0, len(signals.layout(B1)[0])) and keys == [] and used == []


def test_field_availability_counts_what_the_input_holds():
    rows = {r["field"]: r for r in signals.field_availability([item_of(i) for i in range(5)])}
    assert (rows["frequency"]["n_candidates"], rows["frequency"]["n_available"]) == (26, 26)
    assert (rows["span_logp_mean_max"]["n_available"], rows["span_logp_mean_max"]["state"]) == (25, "partly available")
    assert (rows["span_len"]["n_available"], rows["span_len"]["state"]) == (0, "absent from the input")
    assert rows["support_starts"]["state"] == "available"
    stripped = {r["field"]: r for r in signals.field_availability([item_of(0, strip_starts=True)])}
    assert stripped["support_starts"]["state"] == "absent from the input"


def test_a_prefix_share_outside_zero_to_one_is_refused():
    with pytest.raises(ValueError, match="prefix"):
        signals.layout({"prefix_shares": [0.5, 1.0]})


def test_the_pool_rank_correlation_by_hand():
    """p-basic: frequencies 5, 1, 3, 4, 1, 2 (ranks 5, 0.5, 3, 4, 0.5, 2) and A 1.5, -2, 0.5, 2.5, -1, 3 (ranks 3, 0,
    2, 4, 1, 5): covariance sum 10, squared deviations 17 and 17.5."""
    assert bob_dee()["pool_freq_a_rank_corr"] == pytest.approx(10 / math.sqrt(17 * 17.5))
