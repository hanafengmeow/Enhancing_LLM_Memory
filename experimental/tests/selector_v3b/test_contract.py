"""The selector_v3_1 record contract: keys, what an item may hold, what a pair may point at, what a feature may be
called, and joins that never drop a row silently."""

import copy
import math

import pytest

from experimental.selector_v3b import adapter, contract, fixtures




def items() -> dict:
    return {r["paper_id"]: adapter.item_from_v2_bundle(r, fixtures.split(), **fixtures.VIEW)[0]
            for r in fixtures.bundle_rows()}


def pair(item: dict, slot: int, candidate_id: int) -> dict:
    return {**{k: item[k] for k in contract.ITEM_KEY}, "incumbent_slot": slot, "candidate_id": candidate_id}


def test_the_key_is_the_design_notes_eight_fields_in_order():
    assert contract.SCHEMA == "selector_v3_1"
    assert contract.PAIR_KEY == ("task", "split_version", "model", "model_revision", "k", "item_id",
                                 "incumbent_slot", "candidate_id")
    assert contract.ITEM_KEY == contract.PAIR_KEY[:6]


def test_every_fixture_item_passes_and_keeps_its_spellings_apart():
    got = items()
    for item in got.values():
        contract.check_item(item)
    texts = [c["text"] for c in got["p-basic"]["candidates"]]
    assert "Ann Lee" in texts and "A. Lee" in texts                    # no identity merging


def test_an_unmatched_incumbent_is_kept_with_no_candidate_id():
    inc = items()["p-basic"]["incumbents"]
    assert [(i["slot"], i["text"], i["candidate_id"]) for i in inc] == [(0, "Ann Lee", 1), (1, "Bob Kay", 2),
                                                                         (2, "Cy Poe", None)]


def test_an_empty_pool_is_an_item_with_no_candidate():
    item = items()["p-empty"]
    assert item["candidates"] == [] and [i["candidate_id"] for i in item["incumbents"]] == [None]


@pytest.mark.parametrize("change, error", [
    (lambda it: it.update(schema="selector_v3_0"), "schema"),
    (lambda it: it.pop("model_revision"), "model_revision"),
    (lambda it: it.update(task="trivia"), "task"),
    (lambda it: it["candidates"].append(dict(it["candidates"][0])), "candidate id"),
    (lambda it: it["candidates"][1].update(text=it["candidates"][0]["text"]), "text"),
    (lambda it: it["candidates"][0].update(frequency=0), "frequency"),
    (lambda it: it["candidates"][0].update(support_starts=[0, 1, 2, 4]), "support_starts"),
    (lambda it: it["candidates"][0].update(a_score=math.nan), "a_score"),
    (lambda it: it["candidates"][0].update(gold=1), "gold"),
    (lambda it: it.update(citation_bin="9-16"), "citation_bin"),
    (lambda it: it["incumbents"][2].update(candidate_id=3), "incumbent"),
    (lambda it: it["incumbents"][0].update(candidate_id=None), "incumbent"),
    (lambda it: it["incumbents"][1].update(slot=5), "slot"),
])
def test_a_broken_item_is_refused(change, error):
    item = copy.deepcopy(items()["p-basic"])
    change(item)
    with pytest.raises(contract.ContractError, match=error):
        contract.check_item(item)


def test_a_start_beyond_the_view_k_is_refused_as_a_future_start():
    item = copy.deepcopy(items()["p-basic"])                         # k = 8: starts 0 .. 7
    item["candidates"][0]["support_starts"] = [0, 1, 2, 4, 8]
    with pytest.raises(contract.ContractError, match="future start"):
        contract.check_item(item)


def test_a_test_paper_is_refused_by_its_own_error():
    item = copy.deepcopy(items()["p-basic"])
    item["part"] = "test"
    with pytest.raises(contract.TestAccessError):
        contract.check_item(item)


def test_pairs_point_at_a_matched_slot_and_a_pool_candidate_that_is_no_incumbent():
    item = items()["p-basic"]
    contract.check_pairs([pair(item, 0, 4), pair(item, 1, 4), pair(item, 1, 6)], item)
    for bad, error in [([pair(item, 0, 4), pair(item, 0, 4)], "duplicate"),
                       ([pair(item, 2, 4)], "not in the pool"),               # slot 2 is the unmatched Cy Poe
                       ([pair(item, 7, 4)], "slot"),
                       ([pair(item, 0, 99)], "wrong pool"),
                       ([pair(item, 0, 2)], "incumbent"),                     # candidate 2 is the incumbent Bob Kay
                       ([{**pair(item, 0, 4), "k": 16}], "another view"),
                       ([{k: v for k, v in pair(item, 0, 4).items() if k != "candidate_id"}], "candidate_id")]:
        with pytest.raises(contract.ContractError, match=error):
            contract.check_pairs(bad, item)


@pytest.mark.parametrize("name", ["gold_match", "delta_recall", "y_gain", "new_citation_bin", "paper_id", "item_id",
                                  "block_id", "oracle_net", "rule_win_rate", "outcome", "new_label"])
def test_a_feature_named_after_an_outcome_a_label_a_citation_or_an_id_is_refused(name):
    with pytest.raises(contract.ContractError, match="forbidden"):
        contract.check_feature_names(["old_freq_frac", name])


def test_feature_names_are_unique_and_the_usual_ones_pass():
    contract.check_feature_names(["old_freq_frac", "new_a", "new_a_label_mass", "b_vote_rate_new", "rule_rgr"])
    with pytest.raises(contract.ContractError, match="duplicate"):
        contract.check_feature_names(["new_a", "old_a", "new_a"])


def test_a_required_join_refuses_missing_keys_and_an_optional_one_reports_them():
    right = {("p", 1): "x", ("p", 2): "y"}
    assert contract.exact_join([("p", 2), ("p", 1)], right, "scores") == ["y", "x"]
    with pytest.raises(contract.ContractError, match="1 of 3"):
        contract.exact_join([("p", 1), ("p", 3), ("p", 2)], right, "scores")
    values, missing = contract.left_join([("p", 1), ("p", 3)], right)
    assert values == ["x", None] and missing == [("p", 3)]


def test_the_filter_log_counts_every_drop_with_its_reason():
    log = contract.FilterLog()
    log.record("pairs", "challenger rarer than the incumbent", 10, 7)
    log.record("pairs", "top ten", 7, 7)
    assert log.rows[0] == {"step": "pairs", "reason": "challenger rarer than the incumbent", "n_in": 10, "n_out": 7,
                           "n_dropped": 3}
    assert log.dropped() == 3
    with pytest.raises(contract.ContractError):
        log.record("pairs", "grew", 7, 8)


# -- findings of the independent review (2026-12-18) --------------------------

@pytest.mark.parametrize("name", ["old_authors_n", "group", "new_y_gain", "candidate_id", "incumbent_slot", "part",
                                  "goldmatch", "Gold", "is_correct", "new_block", "pub_year", "old_field",
                                  "new_Citation_count"])
def test_names_the_first_filter_let_through_are_refused(name):
    with pytest.raises(contract.ContractError, match="forbidden"):
        contract.check_feature_names(["old_freq_frac", name])


def test_every_column_of_every_stage_still_passes_the_stricter_filter():
    from experimental.selector_v3b import signals, sources
    from experimental.selector_v3b.reference import v2_reference
    from experimental.selector_v3b.rules import actions, indicators
    from experimental.selector_v3b.votes import features
    cfg = sources.load_config()
    names = [*v2_reference.FEATURE_SETS["freq_a_path_span"], *signals.layout(cfg["b1"])[0], *features.FEATURE_NAMES,
             *indicators.names(cfg["b3"]), *actions.add_names(cfg["b3"]), *actions.delete_names(cfg["b3"])]
    contract.check_feature_names(names)
    assert len(names) == 58 + 94 + 30 + 33 + 4


@pytest.mark.parametrize("field, value", [("path_prob_sum", math.nan), ("span_logp_mean_max", math.inf),
                                          ("start_logp_max", -math.inf)])
def test_a_non_finite_path_or_span_value_is_refused_like_a_non_finite_a(field, value):
    item = copy.deepcopy(items()["p-basic"])
    item["candidates"][0][field] = value
    with pytest.raises(contract.ContractError, match=field):
        contract.check_item(item)


# -- second independent review (2026-12-18) --------------------------------------------------------------------

@pytest.mark.parametrize("name", ["target", "new_target", "y", "gain", "n_hits", "em", "new_win", "paperid",
                                  "ncitations", "cited_by"])
def test_more_names_of_an_outcome_or_an_identifier_are_refused(name):
    with pytest.raises(contract.ContractError, match="forbidden"):
        contract.check_feature_names(["old_freq_frac", name])


@pytest.mark.parametrize("change, error", [
    (lambda c: c.update(a_score=c["a_score"] + 1.0), "a_score"),           # not l_yes - l_no
    (lambda c: c.update(a_label_mass=7.5), "a_label_mass"),
    (lambda c: c.update(a_label_mass=0.0), "a_label_mass"),
    (lambda c: c.update(has_path=2), "has_path"),
])
def test_an_a_readout_that_contradicts_itself_and_a_flag_that_is_no_flag_are_refused(change, error):
    item = copy.deepcopy(items()["p-basic"])
    change(item["candidates"][0])
    with pytest.raises(contract.ContractError, match=error):
        contract.check_item(item)
