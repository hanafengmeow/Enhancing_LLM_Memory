"""The current version of A's export (1546d2e0): A keeps its own field names and adds companion keys under B's names
(its CONTRACT_ALIGNMENT.md), names the entries of the two hash dictionaries, accepts "abstained" as an alias, and
ships bundle-layout fixtures with a split manifest. B reads the companions only to check them against A's own
fields: a record whose two spellings disagree is refused."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from experimental.selector_v3b import adapter, contract, signals, sources
from experimental.selector_v3b.interface import a_records
from experimental.selector_v3b.reference import v2_reference, v2_source

HERE = Path(__file__).parent / "a_1546d2e0"
CFG = sources.load_config()
SCHEMA = json.loads((HERE / "schema_selector_v3_1.json").read_text())
OLD_SCHEMA = json.loads((HERE.parent / "a_b9718da0" / "schema_selector_v3_1.json").read_text())
GOLDEN = json.loads((HERE / "records_golden.json").read_text())
VIEW = {"task": "starts_choice", "model": "tiny-model", "model_revision": "rev0", "pool_run": "people/shared-fixture",
        "greedy_origin": "paper_input", "prompt_hashes": {"A": "a" * 64}, "source_hashes": {"bundle": "b" * 64}}


def lines(name: str) -> list[dict]:
    return [json.loads(line) for line in (HERE / name).read_text().splitlines()]


def candidates(item_id: str) -> list[dict]:
    return copy.deepcopy([r for r in GOLDEN["candidate_records"] if r["item_id"] == item_id])


def test_as_declared_mapping_is_the_mapping_b_implements():
    declared = dict(SCHEMA["v3b_field_mapping"])
    assert declared.pop("schema_version") == "schema" and declared.pop("abstention") == a_records.STATE_MAP["abstention"]
    assert declared.pop("prompt_sha256") == a_records.META_MAP["prompt_sha256"] == "prompt_hashes"
    assert declared.pop("source_sha256") == a_records.META_MAP["source_sha256"] == "source_hashes"
    assert declared == {a: b for a, b in a_records.CANDIDATE_MAP.items() if a in declared} and len(declared) == 6
    assert set(a_records.COMPANIONS) == set(declared) | {"schema_version", "signal_state"}
    assert SCHEMA["signal_state_aliases"] == {"abstained": "abstention"} and "signal_state_aliases" not in OLD_SCHEMA


def test_every_key_of_as_records_is_one_b_names():
    known = (set(a_records.META_MAP) | set(a_records.CANDIDATE_MAP) | set(a_records.PAIR_MAP) | {"schema_version"}
             | set(a_records.COMPANIONS.values()) | {"prompt_hashes", "source_hashes"})
    seen = {k for r in GOLDEN["candidate_records"] + GOLDEN["pair_records"] for k in r}
    assert seen <= known, sorted(seen - known)


def test_the_companions_are_checked_against_as_own_fields_and_the_named_hashes_are_kept():
    item, report = a_records.item_from_a_candidate_records(candidates("fx_spell"), "J. Smith; Other Wrong", "stop",
                                                           a_schema=SCHEMA)
    assert item["prompt_hashes"] == {"A": "0" * 64} and item["source_hashes"] == {"primary": "1" * 64}
    assert [(c["candidate_id"], c["frequency"], c["a_score"], c["support_starts"]) for c in item["candidates"]][:2] == [
        (1, 2, 1.5, [0, 2]), (2, 3, 2.9, [1, 3, 4])]
    assert not any("which prompt" in m for m in report["missing"])          # A now names the hash's prompt


@pytest.mark.parametrize("change, error", [
    (lambda r: r.update(a_score=9.9), "a_score"),
    (lambda r: r.update(frequency=7), "frequency"),
    (lambda r: r.update(a_l_no=None), "a_l_no"),
    (lambda r: r.update(support_starts=[1]), "support_starts"),
    (lambda r: r.update(v3b_signal_state="abstained"), "v3b_signal_state"),
    (lambda r: r.update(schema="selector_v3_0"), "schema"),
    (lambda r: r.update(prompt_hashes={"A": "9" * 64}), "prompt_hashes"),
    (lambda r: r.update(source_hashes="1" * 64), "source_hashes"),
])
def test_a_record_whose_two_spellings_disagree_is_refused(change, error):
    records = candidates("fx_spell")
    change(records[1])
    with pytest.raises(contract.ContractError, match=error):
        a_records.item_from_a_candidate_records(records, "J. Smith; Other Wrong", "stop", a_schema=SCHEMA)


def test_the_alias_abstained_is_read_only_under_a_schema_that_declares_it():
    rows = lines("fixtures_for_b.jsonl")
    rows[0]["options"][1]["signal_state"] = "abstained"
    items, _, report = a_records.items_from_a_items(rows, a_schema=SCHEMA)
    assert items[0]["candidates"][1]["a_state"] == contract.ABSTAINED and report["candidates_by_state"]["abstained"] == 1
    for schema in (OLD_SCHEMA, None):
        with pytest.raises(contract.ContractError, match="signal_state"):
            a_records.items_from_a_items(rows, a_schema=schema)


def test_the_current_items_and_pair_records_reach_the_matrices():
    items, outside, _ = a_records.items_from_a_items(lines("fixtures_for_b.jsonl"), a_schema=SCHEMA)
    pairs = [a_records.pairs_from_a_pair_records([r for r in GOLDEN["pair_records"] if r["item_id"] == i["item_id"]], i)
             for i in items]
    v2 = CFG["v2"]
    assert pairs == [v2_reference.pairs(i, v2["max_challengers"], v2["allow_equal_frequency"]) for i in items]
    xv, _, keys = v2_reference.matrix(items, pairs, "freq_a_path_span")
    xs, names, keys_b1, _ = signals.pair_matrix(items, pairs, CFG["b1"])
    assert keys == keys_b1 and xv.shape == (8, 58) and np.isfinite(xv).all() and xs.shape == (8, 94)
    spell = {c["text"]: c["support_starts"] for c in items[2]["candidates"]}
    assert spell == {"J. Smith": [0, 2], "John Smith": [1, 3, 4], "Other Wrong": [0], "Ada Lin": [2, 5]}
    assert set(outside) == {"fx_normal", "fx_empty", "fx_spell", "fx_unmatched", "fx_nospan"}


def test_as_shared_bundle_rows_and_split_manifest_go_through_bs_bundle_adapter():
    """The rows A and B now share are in the V2 bundle layout: B's own adapter and split loader read them as they
    are. Their options carry A's signal_state, which the item keeps; both spellings of the starts must agree."""
    path = "experimental/config/selector_v3a/shared_split_manifest.csv"
    sha = CFG["a_interface"]["versions"]["1546d2e0"][path]
    split = adapter.load_split(HERE / "shared_split_manifest.csv", sha, {"build": 4, "tune": 4, "test": 1})
    assert split["test_ids"] == {"sh-test-excluded"}
    rows = lines("shared_bundle_fixtures.jsonl")
    got = {r["paper_id"]: adapter.item_from_v2_bundle(r, split, **VIEW) for r in rows}
    assert len(got) == 8 and {i["part"] for i, _ in got.values()} == {"build", "tune"}
    old, new = got["sh-abstain"][0]["candidates"]
    assert (old["a_state"], old["a_score"], new["a_state"]) == (contract.ABSTAINED, 0.0, contract.MEASURED)
    assert got["sh-basic"][0]["candidates"][0]["support_starts"] == [0, 1, 2, 4, 6]
    assert got["sh-basic"][1] == {"gold": ["Ann Lee", "Dee Roe"], "citation_bin": "129-256"}
    with pytest.raises(contract.TestAccessError):
        adapter.item_from_v2_bundle({**rows[0], "paper_id": "sh-test-excluded", "part": "test"}, split, **VIEW)
    bad = copy.deepcopy(rows[0])
    bad["options"][0]["supporting_starts"] = [0, 1, 2, 4, 5]                 # the two spellings of the starts differ
    with pytest.raises(contract.ContractError, match="support_starts"):
        adapter.item_from_v2_bundle(bad, split, **VIEW)
    bad = copy.deepcopy(rows[0])
    bad["options"][0]["signal_state"] = "sure"
    with pytest.raises(contract.ContractError, match="signal_state"):
        adapter.item_from_v2_bundle(bad, split, **VIEW)


def test_the_shared_rows_give_the_same_58_columns_in_bs_copy_and_in_the_v2_source():
    usable, reason = v2_source.state()
    if not usable:
        pytest.skip(reason)
    path = "experimental/config/selector_v3a/shared_split_manifest.csv"
    split = adapter.load_split(HERE / "shared_split_manifest.csv", CFG["a_interface"]["versions"]["1546d2e0"][path],
                               {"build": 4, "tune": 4, "test": 1})
    rows = lines("shared_bundle_fixtures.jsonl")
    items = [adapter.item_from_v2_bundle(r, split, **VIEW)[0] for r in rows]
    pairs = [v2_reference.pairs(i, CFG["v2"]["max_challengers"], CFG["v2"]["allow_equal_frequency"]) for i in items]
    live = v2_source.run(rows)
    assert [[[p["item_id"], p["incumbent_slot"], p["old_candidate_id"], p["candidate_id"]] for p in ps]
            for ps in pairs] == live["pairs"]
    x, names, _ = v2_reference.matrix(items, pairs, "freq_a_path_span")
    assert list(names) == live["matrices"]["freq_a_path_span"]["names"] and x.shape[0] > 0
    np.testing.assert_array_equal(x, np.asarray(live["matrices"]["freq_a_path_span"]["X"]))
