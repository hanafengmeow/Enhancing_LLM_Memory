"""Stage B2, the votes as pair features: named, grouped and computed per pair; unavailable votes stay NaN; the
identical rows with and without the vote columns."""

import copy
import math

import numpy as np
import pytest
from scipy.stats import spearmanr

from experimental.selector_v3b import adapter, contract, fixtures, sources
from experimental.selector_v3b.votes import features, synthetic, tables

SETTINGS = sources.load_config()["b2"]
SHORT, LONG, paper_row = synthetic.SHORT, synthetic.LONG, synthetic.paper_row


def window_rows(paper: dict, k: int, reply_of) -> list[dict]:
    return synthetic.window_rows(paper, k, reply_of, SETTINGS)


def picker(*order: str):
    return synthetic.picker(SETTINGS["empty_reply"], *order)


def basic():
    return synthetic.basic(SETTINGS)


def basic_item():
    item = adapter.item_from_v2_bundle(fixtures.bundle_rows()[0], fixtures.split(), **fixtures.VIEW)[0]
    key = {k: item[k] for k in contract.ITEM_KEY}
    pairs = [{**key, "incumbent_slot": s, "candidate_id": c} for s, c in ((0, 4), (1, 6), (0, 3))]
    return item, pairs


def basic_table():
    paper, rows = basic()
    return tables.vote_table(paper, rows, SETTINGS, 8)


def test_pair_vote_features_are_named_grouped_and_computed_per_pair():
    item, pairs = basic_item()
    X, names, report = features.pair_vote_features(item, pairs, basic_table())
    assert X.shape == (3, len(names)) and X.dtype == np.float64 and names == features.FEATURE_NAMES
    assert all(n.startswith("b_") for n in names)
    contract.check_feature_names(names)
    assert sorted(n for group in features.GROUPS.values() for n in group) == sorted(names)
    assert {"b2_raw", "b2_relative", "b2_agreement_with_a", "b2_position", "b2_uncertainty",
            "b2_alternate_denominator"} == set(features.GROUPS)
    col = {n: X[:, j] for j, n in enumerate(names)}
    assert col["b_old_rate"].tolist() == [1.0, 0.0, 1.0] and col["b_new_rate"].tolist() == [1.0, 0.0, 0.0]
    assert col["b_rate_diff"].tolist() == [0.0, 0.0, -1.0]
    assert col["b_old_votes"].tolist() == [6.0, 0.0, 6.0] and col["b_appearances"].tolist() == [6.0] * 3
    assert col["b_new_margin_to_best"].tolist() == [0.0, -1.0, -1.0]
    assert col["b_agree_sign_with_a"].tolist() == [0.0, 0.0, 1.0]      # Ann Lee -> A. Lee: votes and A both say keep
    assert col["b_both_favor_new"].tolist() == [0.0, 0.0, 0.0]
    assert col["b_interval_overlap"].tolist() == [1.0, 1.0, 0.0]
    assert col["b_old_measured"].tolist() == [1.0] * 3
    rates = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    a = [c["a_score"] for c in item["candidates"]]
    assert col["b_pool_rank_corr_with_a"].tolist() == pytest.approx([spearmanr(rates, a).statistic] * 3)
    assert report["availability"] == contract.MEASURED and report["n_pairs"] == 3 and report["n_unavailable"] == 0


def test_unavailable_votes_are_nan_in_every_column_and_reported_never_zero():
    item, pairs = basic_item()
    X, names, report = features.pair_vote_features(item, pairs, None)
    assert X.shape == (3, len(features.FEATURE_NAMES)) and np.isnan(X).all()
    assert report == {"availability": contract.UNAVAILABLE, "model_checked": False, "n_pairs": 3, "n_unavailable": 3,
                      "n_abstained_old": 0, "n_abstained_new": 0, "n_no_valid_reply_old": 0,
                      "n_no_valid_reply_new": 0, "undefined": {}}


def test_an_abstained_candidate_is_flagged_and_a_missing_a_score_gives_nan_agreement_only():
    item, pairs = basic_item()
    paper = paper_row("p-basic", SHORT)
    table = tables.vote_table(paper, window_rows(paper, 8, picker()), SETTINGS, 8)
    X, names, report = features.pair_vote_features(item, pairs, table)
    col = {n: X[:, j] for j, n in enumerate(names)}
    assert col["b_old_measured"].tolist() == [0.0] * 3 and report["n_abstained_new"] == 3
    assert np.isnan(col["b_old_alt_voting_rate"]).all() and "b_old_alt_voting_rate" in report["undefined"]
    item["candidates"][3]["a_score"] = None                                 # Dee Roe: no A readout
    X, names, _ = features.pair_vote_features(item, pairs, basic_table())
    col = {n: X[:, j] for j, n in enumerate(names)}
    assert math.isnan(col["b_agree_sign_with_a"][0]) and not math.isnan(col["b_agree_sign_with_a"][2])
    assert np.isnan(col["b_pool_rank_corr_with_a"]).all() and not np.isnan(col["b_rate_diff"]).any()


def test_a_table_that_is_not_the_items_pool_is_refused_and_no_pairs_give_no_rows():
    item, pairs = basic_item()
    table = basic_table()
    assert features.pair_vote_features(item, [], table)[0].shape == (0, len(features.FEATURE_NAMES))
    with pytest.raises(contract.ContractError, match="keys have no row"):
        features.pair_vote_features(item, pairs, table[:-1])
    swapped = copy.deepcopy(table)
    swapped[0]["text"], swapped[1]["text"] = swapped[1]["text"], swapped[0]["text"]
    with pytest.raises(contract.ContractError, match="text"):
        features.pair_vote_features(item, pairs, swapped)
    with pytest.raises(contract.ContractError, match="twice"):
        features.pair_vote_features(item, pairs, table + table[:1])
    with pytest.raises(contract.ContractError):
        features.pair_vote_features(item, pairs + pairs[:1], table)             # a duplicate pair key


def test_the_same_rows_with_and_without_the_vote_columns():
    item, pairs = basic_item()
    vote_x, vote_names, _ = features.pair_vote_features(item, pairs, basic_table())
    base_x, base_names = np.arange(6.0).reshape(3, 2), ("old_freq_frac", "new_freq_frac")
    views = features.paired_views(pairs, base_x, base_names, pairs, vote_x, vote_names)
    assert views["keys"] == [contract.pair_key(p) for p in pairs]
    assert views["without"][1] == base_names and views["with"][1] == base_names + vote_names
    assert np.array_equal(views["without"][0], base_x) and np.array_equal(views["with"][0][:, :2], base_x)
    assert np.array_equal(views["with"][0][:, 2:], vote_x, equal_nan=True)
    for bad in [(pairs[::-1], base_x, base_names, pairs, vote_x, vote_names),
                (pairs, base_x[:2], base_names, pairs, vote_x, vote_names),
                (pairs, base_x, base_names, pairs[:2], vote_x[:2], vote_names),
                (pairs, base_x, ("b_old_rate", "x"), pairs, vote_x, vote_names)]:
        with pytest.raises(contract.ContractError):
            features.paired_views(*bad)


# -- findings of the independent review (2026-12-18) --------------------------

def test_votes_of_another_paper_k_or_model_are_refused_even_when_the_names_are_the_same():
    item, pairs = basic_item()
    other = paper_row("p-other", SHORT)
    with pytest.raises(contract.ContractError, match="another view"):
        features.pair_vote_features(item, pairs, tables.vote_table(other, window_rows(other, 8, picker()), SETTINGS, 8))
    paper = paper_row("p-basic", SHORT)
    k16 = tables.vote_table(paper, window_rows(paper, 16, picker("Dee Roe")), SETTINGS, 16)
    with pytest.raises(contract.ContractError, match="another view"):
        features.pair_vote_features(item, pairs, k16)
    rows = window_rows(paper, 8, picker("Dee Roe"))
    with pytest.raises(contract.ContractError, match="another view"):
        features.pair_vote_features(item, pairs, tables.vote_table(paper, rows, SETTINGS, 8, model="other-model"))
    named = tables.vote_table(paper, rows, SETTINGS, 8, model="tiny-model")
    assert features.pair_vote_features(item, pairs, named)[2]["model_checked"] is True
    assert features.pair_vote_features(item, pairs, basic_table())[2]["model_checked"] is False     # said, not assumed


def test_a_test_part_item_never_gets_vote_features():
    item, pairs = basic_item()
    item["part"] = "test"
    with pytest.raises(contract.TestAccessError):
        features.pair_vote_features(item, pairs, basic_table())


def test_the_rates_the_rules_read_are_the_parsers_and_the_states_come_apart_from_them():
    paper = paper_row("p-basic", SHORT)
    silent = tables.vote_table(paper, window_rows(paper, 8, picker()), SETTINGS, 8)          # every window NO_MATCH
    assert features.b_rates(silent) == {i: 0.0 for i in range(1, 7)}       # shown and not picked: the parser's zero
    assert set(features.b_states(silent).values()) == {contract.ABSTAINED}
    assert features.b_rates(None) is None and features.b_states(None) is None


# -- second independent review (2026-12-18): a name no window could be read for ------------------------------

def test_a_candidate_with_no_readable_window_is_told_apart_from_an_abstained_one_in_the_matrix():
    item, pairs = basic_item()
    paper = paper_row("p-basic", SHORT)
    unread = tables.vote_table(paper, window_rows(paper, 8, lambda _w, _s: ("Nobody Here", "stop")), SETTINGS, 8)
    silent = tables.vote_table(paper, window_rows(paper, 8, picker()), SETTINGS, 8)
    assert {t["state"] for t in unread} == {tables.NO_VALID_REPLY} and {t["state"] for t in silent} == {contract.ABSTAINED}
    xu, names, report_u = features.pair_vote_features(item, pairs, unread)
    xs, _, report_s = features.pair_vote_features(item, pairs, silent)
    assert len(names) == 30 and {"b_old_abstained", "b_new_abstained"} <= set(features.GROUPS["b2_raw"])
    col = {n: j for j, n in enumerate(names)}
    assert xu[:, col["b_new_measured"]].tolist() == xs[:, col["b_new_measured"]].tolist() == [0.0, 0.0, 0.0]
    assert xu[:, col["b_new_abstained"]].tolist() == [0.0, 0.0, 0.0]           # nothing was read: not an abstention
    assert xs[:, col["b_new_abstained"]].tolist() == [1.0, 1.0, 1.0]
    assert (report_u["n_no_valid_reply_new"], report_u["n_abstained_new"]) == (3, 0)
    assert (report_s["n_no_valid_reply_new"], report_s["n_abstained_new"]) == (0, 3)
    assert features.b_states(unread)[1] == tables.NO_VALID_REPLY and features.b_rates(unread)[1] == 0.0
