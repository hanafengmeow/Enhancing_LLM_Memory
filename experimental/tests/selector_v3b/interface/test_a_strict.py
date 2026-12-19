"""The adapter from A's export after the second independent review (2026-12-18): nothing of an A row is repaired,
ignored or taken on trust. A number that is not an integer where one is expected, starts out of order, an unknown
key, a flag that contradicts its values, hashes that are not the item's: each is refused by name."""

import copy
import json
from pathlib import Path

import pytest

from experimental.selector_v3b import contract
from experimental.selector_v3b.interface import a_records

HERE = Path(__file__).parent / "a_1546d2e0"
SCHEMA = json.loads((HERE / "schema_selector_v3_1.json").read_text())
GOLDEN = json.loads((HERE / "records_golden.json").read_text())


def rows() -> list[dict]:
    return [json.loads(line) for line in (HERE / "fixtures_for_b.jsonl").read_text().splitlines()]


def view_row() -> dict:
    row = rows()[2]                                                  # fx_spell, in the views_v1 shape
    row.update(schema="selector_v3_1", paper_id=row["item_id"], lists_run="lists/fixture-lists",
               prompt_hashes={"A": row["prompt_sha256"]},
               source_hashes={"runs/lists/x.jsonl.gz": "2" * 64, "aggregate": row["source_sha256"]})
    return row


def records(kind: str, item_id: str = "fx_spell") -> list[dict]:
    return copy.deepcopy([r for r in GOLDEN[kind] if r["item_id"] == item_id])


@pytest.mark.parametrize("change, error", [
    (lambda r: r.update(schema="selector_v9_other"), "schema"),
    (lambda r: r.update(delta_m=1), "unknown"),
    (lambda r: r.update(label="x"), "unknown"),
    (lambda r: r["options"][0].update(y_gain=1), "unknown"),
    (lambda r: r.update(k=8.9), "k"),
    (lambda r: r["options"][0].update(candidates=2.5), "candidates"),
    (lambda r: r["options"][1].update(supporting_starts=[4, 1, 3], support_starts=[4, 1, 3]), "supporting_starts"),
    (lambda r: r["options"][0].update(has_path=2), "has_path"),
    (lambda r: r["options"][0].update(path_prob_sum=None), "path_prob_sum"),
    (lambda r: r["options"][0].update(has_path=0), "has_path"),
    (lambda r: r["options"][0].update(has_span=1, span_logp_mean_max=None), "span_logp_mean_max"),
    (lambda r: r["options"][0].update(score=5.0), "a_score"),
    (lambda r: r["options"][0].update(label_mass=7.5), "a_label_mass"),
    (lambda r: r["source_hashes"].update(gold_authors="x"), "source_hashes"),
    (lambda r: r["source_hashes"].update(extra="not-a-hash"), "source_hashes"),
])
def test_a_view_row_is_never_repaired_or_read_past(change, error):
    row = view_row()
    change(row)
    with pytest.raises(contract.ContractError, match=error):
        a_records.items_from_a_items([row], a_schema=SCHEMA)


def test_the_untouched_view_row_and_the_stored_records_still_pass():
    item = a_records.items_from_a_items([view_row()], a_schema=SCHEMA)[0][0]
    assert item["a_single_hashes"] == {"prompt_sha256": "0" * 64, "source_sha256": "1" * 64}
    assert item["greedy_finish"] == "stop"
    built, _ = a_records.item_from_a_candidate_records(records("candidate_records"), "J. Smith; Other Wrong", "stop",
                                                       a_schema=SCHEMA)
    assert len(a_records.pairs_from_a_pair_records(records("pair_records"), built)) == 4


def test_a_greedy_finish_a_does_not_give_stays_none():
    row = view_row()
    row["greedy_finish"] = None
    assert a_records.items_from_a_items([row], a_schema=SCHEMA)[0][0]["greedy_finish"] is None


@pytest.mark.parametrize("change, error", [
    (lambda r: r.update(incumbent_slot=0.9), "incumbent_slot"),
    (lambda r: r.update(y_gain=1), "unknown"),
    (lambda r: r.update(source_hashes={**r["source_hashes"], "file1": "9" * 64}), "source_hashes"),
    (lambda r: r.update(prompt_hashes={"A": r["prompt_sha256"], "B": "8" * 64}), "prompt_hashes"),
])
def test_a_pair_record_is_held_to_its_items_hashes_and_to_integers(change, error):
    item, _ = a_records.item_from_a_candidate_records(records("candidate_records"), "J. Smith; Other Wrong", "stop",
                                                      a_schema=SCHEMA)
    pairs = records("pair_records")
    change(pairs[0])
    with pytest.raises(contract.ContractError, match=error):
        a_records.pairs_from_a_pair_records(pairs, item)


def test_a_pair_record_whose_single_hash_is_another_entry_of_the_items_dictionary_is_refused():
    item = a_records.items_from_a_items([view_row()], a_schema=SCHEMA)[0][0]      # source: a file hash and "aggregate"
    pairs = records("pair_records")
    for p in pairs:                                                               # the item's hashes, as a view writes
        p.update(source_hashes=dict(item["source_hashes"]), source_sha256="1" * 64)
    assert len(a_records.pairs_from_a_pair_records(pairs, item)) == 4
    pairs[0]["source_sha256"] = "2" * 64                 # a value of the dictionary, but not the item's single hash
    with pytest.raises(contract.ContractError, match="source_sha256"):
        a_records.pairs_from_a_pair_records(pairs, item)


def test_a_candidate_record_with_an_unknown_key_is_refused():
    recs = records("candidate_records")
    recs[1]["delta_recall"] = 0.5
    with pytest.raises(contract.ContractError, match="unknown"):
        a_records.item_from_a_candidate_records(recs, "J. Smith; Other Wrong", "stop", a_schema=SCHEMA)


def test_with_no_item_nothing_is_struck_from_the_missing_list():
    report = a_records.items_from_a_items([], a_schema=SCHEMA)[2]
    assert len(report["missing"]) == 5
