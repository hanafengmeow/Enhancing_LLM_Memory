"""The interface with V3-A, field by field: A's export at b9718da0 (its five fixture items, its schema, and the
candidate and pair records its own code builds, stored here as A wrote them) adapted to selector_v3b items, through
to the feature matrices. Both sides call their schema selector_v3_1 and name the fields differently; every difference
is mapped here explicitly, and what A does not export is reported as missing, never filled in."""

import copy
import hashlib
import json
import math
from pathlib import Path

import pytest

from experimental.selector_v3b import contract, sources
from experimental.selector_v3b.interface import a_records

HERE = Path(__file__).parent / "a_b9718da0"            # the first export, kept reproducible
CFG = sources.load_config()
A_FILES = {"fixtures_for_b.jsonl": "experimental/config/selector_v3a/fixtures_for_b.jsonl",
           "schema_selector_v3_1.json": "experimental/config/selector_v3a/schema_selector_v3_1.json"}
SCHEMA = json.loads((HERE / "schema_selector_v3_1.json").read_text())
GOLDEN = json.loads((HERE / "records_golden.json").read_text())


def a_items() -> list[dict]:
    return [json.loads(line) for line in (HERE / "fixtures_for_b.jsonl").read_text().splitlines()]


def adapted() -> dict:
    items, outside, report = a_records.items_from_a_items(a_items())
    return {"items": {i["item_id"]: i for i in items}, "outside": outside, "report": report}


def a_candidates(item_id: str) -> list[dict]:
    return copy.deepcopy([r for r in GOLDEN["candidate_records"] if r["item_id"] == item_id])


def a_pairs(item_id: str) -> list[dict]:
    return copy.deepcopy([r for r in GOLDEN["pair_records"] if r["item_id"] == item_id])


# -- what is compared: A's bytes and A's schema --------------------------------

def test_the_stored_copies_are_as_bytes_at_the_pinned_commit():
    assert GOLDEN["a_commit"] == "b9718da0" and "b9718da0" in CFG["a_interface"]["versions"]
    for name, path in A_FILES.items():
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == CFG["a_interface"]["versions"]["b9718da0"][path]


def test_both_sides_share_the_name_and_the_join_keys_and_nothing_else_is_assumed():
    assert SCHEMA["schema_version"] == contract.SCHEMA
    assert tuple(SCHEMA["pair_key_fields"]) == contract.PAIR_KEY
    assert tuple(SCHEMA["candidate_key_fields"]) == contract.ITEM_KEY + ("candidate_id",)


def test_every_field_a_requires_is_mapped_checked_or_named_as_kept_outside():
    """A field A adds later fails here until the adapter says what happens to it."""
    known = set(a_records.META_MAP) | set(a_records.CANDIDATE_MAP) | set(a_records.PAIR_MAP) | {"schema_version"}
    for name in ("candidate_key_fields", "pair_key_fields", "metadata_fields", "required_candidate_fields",
                 "required_pair_fields"):
        assert set(SCHEMA[name]) <= known, (name, sorted(set(SCHEMA[name]) - known))
    assert set(SCHEMA["signal_states"]) == set(a_records.STATE_MAP)
    seen = {k for item in a_items() for k in item} | {k for item in a_items() for o in item["options"] for k in o}
    assert seen <= known | set(a_records.OPTION_MAP) | set(a_records.OUTSIDE_X) | {"options"}, sorted(
        seen - known - set(a_records.OPTION_MAP) - set(a_records.OUTSIDE_X))


def test_as_raw_item_is_not_bs_item_without_the_adapter():
    """The finding this file answers: the same schema name, other fields."""
    with pytest.raises(contract.ContractError, match="schema"):
        contract.check_item(a_items()[0])


# -- field by field -----------------------------------------------------------

def test_the_one_prompt_and_source_hash_of_a_become_named_entries_not_guessed_ones():
    item = adapted()["items"]["fx_normal"]
    assert item["prompt_hashes"] == {"a_export": "0" * 64} and item["source_hashes"] == {"a_export": "1" * 64}
    assert "prompt_sha256" not in item and "source_sha256" not in item and "schema_version" not in item
    assert item["schema"] == contract.SCHEMA


def test_abstention_becomes_abstained_and_the_three_states_stay_apart():
    assert a_records.STATE_MAP == {"measured": contract.MEASURED, "abstention": contract.ABSTAINED,
                                   "unavailable": contract.UNAVAILABLE}
    rows = a_items()
    rows[0]["options"][1]["signal_state"] = "abstention"                    # A keeps its numbers for an abstention
    rows[0]["options"][2].update(signal_state="unavailable", score=None, l_yes=None, l_no=None, label_mass=None)
    items, _, report = a_records.items_from_a_items(rows)
    ann, wrong, bo = items[0]["candidates"]
    assert (ann["a_state"], wrong["a_state"], bo["a_state"]) == ("measured", "abstained", "unavailable")
    assert wrong["a_score"] == -1.2 and bo["a_score"] is None and bo["a_l_yes"] is None
    assert report["candidates_by_state"] == {"measured": 9, "abstained": 1, "unavailable": 1}


@pytest.mark.parametrize("change, error", [
    (lambda o: o.update(signal_state="abstained"), "signal_state"),           # B's word is not A's
    (lambda o: o.update(signal_state="unavailable"), "unavailable"),          # unavailable, yet a number is there
    (lambda o: o.update(score=None), "measured"),                             # measured, yet no number
    (lambda o: o.update(score=math.nan), "a_score"),
    (lambda o: o.pop("signal_state"), "signal_state"),
])
def test_a_state_that_contradicts_its_numbers_is_refused(change, error):
    rows = a_items()
    change(rows[0]["options"][0])
    with pytest.raises(contract.ContractError, match=error):
        a_records.items_from_a_items(rows)


def test_score_frequency_and_starts_arrive_under_bs_names_with_as_values():
    a = a_items()[0]["options"][0]
    c = adapted()["items"]["fx_normal"]["candidates"][0]
    assert (c["a_score"], c["a_l_yes"], c["a_l_no"], c["a_label_mass"]) == (a["score"], a["l_yes"], a["l_no"],
                                                                             a["label_mass"])
    assert (c["frequency"], c["support_starts"]) == (a["candidates"], a["supporting_starts"]) == (3, [0, 1, 2])
    assert not {"score", "candidates", "supporting_starts", "option", "signal_state"} & set(c)


def test_candidate_ids_and_texts_are_as_in_pool_order_with_spellings_apart():
    spell = adapted()["items"]["fx_spell"]
    assert [(c["candidate_id"], c["text"]) for c in spell["candidates"]] == [
        (1, "J. Smith"), (2, "John Smith"), (3, "Other Wrong"), (4, "Ada Lin")]


def test_slots_are_zero_based_in_the_answers_order_and_an_unmatched_incumbent_is_kept():
    got = adapted()["items"]
    assert [(i["slot"], i["text"], i["candidate_id"]) for i in got["fx_unmatched"]["incumbents"]] == [
        (0, "Unseen Name", None), (1, "Seen Wrong", 1)]
    assert [(i["slot"], i["candidate_id"]) for i in got["fx_spell"]["incumbents"]] == [(0, 1), (1, 3)]
    assert got["fx_empty"]["candidates"] == [] and got["fx_empty"]["incumbents"][0]["candidate_id"] is None


def test_the_part_and_the_block_are_as_and_a_test_or_unknown_part_is_refused():
    got = adapted()
    assert {i: v["part"] for i, v in got["items"].items()} == {
        "fx_normal": "build", "fx_empty": "build", "fx_spell": "build", "fx_unmatched": "tune", "fx_nospan": "tune"}
    assert got["items"]["fx_normal"]["block_id"] == "fx_b1"
    assert got["report"]["split_checked"] is False                         # no split was given: said, not assumed
    rows = a_items()
    rows[3]["part"] = "test"
    with pytest.raises(contract.TestAccessError):
        a_records.items_from_a_items(rows)
    rows[3]["part"] = "validation"
    with pytest.raises(contract.ContractError, match="part"):
        a_records.items_from_a_items(rows)


def test_with_a_split_the_part_and_block_must_be_the_splits():
    rows = a_items()[:1]
    split = {"version": "citation_502030_v1", "parts": {"fx_normal": "build"}, "blocks": {"fx_normal": "fx_b1"},
             "test_ids": set()}
    assert a_records.items_from_a_items(rows, split)[2]["split_checked"] is True
    for change, error in [({"parts": {"fx_normal": "tune"}}, "disagrees with the split"),
                          ({"blocks": {"fx_normal": "fx_b9"}}, "block"),
                          ({"parts": {}}, "not in the split"),
                          ({"version": "other_split"}, "split_version")]:
        with pytest.raises(contract.ContractError, match=error):
            a_records.items_from_a_items(rows, {**split, **change})
    with pytest.raises(contract.TestAccessError):
        a_records.items_from_a_items(rows, {**split, "test_ids": {"fx_normal"}})


def test_labels_citation_and_the_fixture_tag_stay_outside_the_item():
    got = adapted()
    assert got["outside"]["fx_normal"] == {"gold_authors": ["Ann Lee", "Bo Park"], "citation_bin": "129-256",
                                           "fixture_case": "normal_multi_author"}
    for item in got["items"].values():
        contract.check_item(item)
        assert not {"gold_authors", "citation_bin", "fixture_case"} & set(item)


def test_a_span_as_flag_zero_is_none_and_an_empty_list_of_starts_is_missing_not_zero_starts():
    nospan = adapted()["items"]["fx_nospan"]["candidates"][0]
    assert nospan["has_span"] == 0 and nospan["span_logp_mean_max"] is None
    rows = a_items()
    rows[0]["options"][0]["supporting_starts"] = []                         # A's default when it has no starts
    items, _, report = a_records.items_from_a_items(rows)
    assert items[0]["candidates"][0]["support_starts"] is None and report["candidates_without_starts"] == 1
    rows[0]["options"][0]["supporting_starts"] = [0, 1]                      # two starts for a frequency of three
    with pytest.raises(contract.ContractError, match="support_starts"):
        a_records.items_from_a_items(rows)
    rows[0]["options"][0]["supporting_starts"] = [0, 1, 8]                   # K is 8
    with pytest.raises(contract.ContractError, match="future start"):
        a_records.items_from_a_items(rows)


def test_the_report_names_what_as_export_does_not_hold():
    missing = adapted()["report"]["missing"]
    for word in ("which prompt", "span token count", "B votes", "model revision"):
        assert any(word in m for m in missing), word


# -- A's flat candidate and pair records ---------------------------------------

def test_as_candidate_records_need_the_greedy_answer_which_they_do_not_hold():
    with pytest.raises(a_records.MissingFromA, match="Greedy answer"):
        a_records.item_from_a_candidate_records(a_candidates("fx_spell"))
    item, report = a_records.item_from_a_candidate_records(a_candidates("fx_spell"), "J. Smith; Other Wrong", "stop")
    contract.check_item(item)
    assert [(c["candidate_id"], c["text"], c["frequency"], c["a_score"]) for c in item["candidates"]][:2] == [
        (1, "J. Smith", 2, 1.5), (2, "John Smith", 3, 2.9)]
    assert all(c["has_path"] is None and c["has_span"] is None and c["path_prob_sum"] is None
               for c in item["candidates"])                                 # not exported: unknown, not "no path"
    assert any("path and span" in m for m in report["missing"])


@pytest.mark.parametrize("change, error", [
    (lambda rs: rs.append(dict(rs[0])), "duplicate"),
    (lambda rs: rs[1].update(pool_run="people/other"), "pool_run"),
    (lambda rs: rs[1].update(prompt_sha256="2" * 64), "prompt_sha256"),
    (lambda rs: rs[1].update(part="tune"), "part"),
    (lambda rs: rs[1].update(k=16), "k"),
    (lambda rs: rs[1].update(text=rs[0]["text"]), "text"),
    (lambda rs: rs[1].pop("label_mass"), "label_mass"),
    (lambda rs: rs[1].update(schema_version="selector_v3_0"), "schema"),
    (lambda rs: rs[1].update(group="known"), "group"),
])
def test_duplicate_or_misaligned_candidate_records_are_refused(change, error):
    records = a_candidates("fx_spell")
    change(records)
    with pytest.raises(contract.ContractError, match=error):
        a_records.item_from_a_candidate_records(records, "J. Smith; Other Wrong", "stop")


def test_as_pair_records_become_bs_pairs_after_every_id_text_and_slot_is_checked():
    item = adapted()["items"]["fx_spell"]
    pairs = a_records.pairs_from_a_pair_records(a_pairs("fx_spell"), item)
    contract.check_pairs(pairs, item)
    assert [(p["incumbent_slot"], p["old_candidate_id"], p["candidate_id"]) for p in pairs] == [
        (0, 1, 2), (0, 1, 4), (1, 3, 2), (1, 3, 4)]
    assert set(pairs[0]) == set(contract.PAIR_KEY) | {"old_candidate_id"}


@pytest.mark.parametrize("change, error", [
    (lambda ps: ps.append(dict(ps[0])), "duplicate"),
    (lambda ps: ps[0].update(incumbent_slot=1), "incumbent"),               # the slot shifted, the texts did not
    (lambda ps: ps[0].update(incumbent_text="Other Wrong"), "incumbent_text"),
    (lambda ps: ps[0].update(incumbent_candidate_id=3), "incumbent_candidate_id"),
    (lambda ps: ps[0].update(candidate_text="Ada Lin"), "candidate_text"),
    (lambda ps: ps[0].update(candidate_id=9), "wrong pool"),
    (lambda ps: ps[0].update(item_id="fx_normal"), "another view"),
    (lambda ps: ps[0].update(source_sha256="3" * 64), "source_sha256"),
    (lambda ps: ps[0].update(part="tune"), "part"),
    (lambda ps: ps[0].pop("candidate_text"), "candidate_text"),
])
def test_a_duplicate_shifted_or_foreign_pair_record_is_refused(change, error):
    item = adapted()["items"]["fx_spell"]
    records = a_pairs("fx_spell")
    change(records)
    with pytest.raises(contract.ContractError, match=error):
        a_records.pairs_from_a_pair_records(records, item)


def test_a_span_value_under_as_flag_zero_is_refused():
    """Review finding 11, on A's shape too: has_span 0 says "no span", a value beside it contradicts it."""
    rows = a_items()
    rows[4]["options"][0]["span_logp_mean_max"] = -1.2
    with pytest.raises(contract.ContractError, match="has_span"):
        a_records.items_from_a_items(rows)
