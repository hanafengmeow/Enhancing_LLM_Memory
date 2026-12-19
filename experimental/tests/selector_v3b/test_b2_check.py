"""The B2 check on real pairs, tested on A's fixture items written as a small view on disk and on synthetic votes:
the same pairs with and without votes, the counts, what stays missing, and that nothing is dropped or zero-filled."""

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from experimental.selector_v3b import b2_check, contract, sources
from experimental.selector_v3b.votes import synthetic, tables

A = Path(__file__).parent / "interface" / "a_1546d2e0"
CFG = sources.load_config()
SCHEMA = json.loads((A / "schema_selector_v3_1.json").read_text())
SPLIT = {"version": "citation_502030_v1", "test_ids": {"fx_test"},
         "parts": {"fx_normal": "build", "fx_empty": "build", "fx_spell": "build", "fx_unmatched": "tune",
                   "fx_nospan": "tune", "fx_test": "test"},
         "blocks": {"fx_normal": "fx_b1", "fx_empty": "fx_b2", "fx_spell": "fx_b3", "fx_unmatched": "fx_b4",
                    "fx_nospan": "fx_b5", "fx_test": "fx_b9"}}


def write_view(folder: Path) -> Path:
    """A's five fixture items and its eight pair records as a views_v1 folder (items and pairs files only)."""
    items = [json.loads(line) for line in (A / "fixtures_for_b.jsonl").read_text().splitlines()]
    pairs = json.loads((A / "records_golden.json").read_text())["pair_records"]
    for name, rows in (("items_enriched.jsonl.gz", items), ("pairs.jsonl.gz", pairs)):
        with gzip.open(folder / name, "wt", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in rows)
    return folder


def votes_for(items: dict, *ids: str) -> dict:
    """A vote table for the named items: every window answers the pool's two most frequent names."""
    out = {}
    for pid in ids:
        item = items[pid]
        top = [c["text"] for c in sorted(item["candidates"], key=lambda c: -c["frequency"])[:2]]
        paper = synthetic.paper_row(pid, [c["text"] for c in item["candidates"]])
        rows = synthetic.window_rows(paper, item["k"], synthetic.picker(CFG["b2"]["empty_reply"], *top), CFG["b2"])
        out[pid] = tables.vote_table(paper, rows, CFG["b2"], item["k"], model=item["model"])
    return out


def loaded(tmp_path):
    log = contract.FilterLog()
    items, pairs = b2_check.read_view(write_view(tmp_path), None, SPLIT, SCHEMA, log)
    return items, pairs, log


def test_the_view_is_read_item_by_item_and_as_pairs_are_checked_against_each_item(tmp_path):
    items, pairs, log = loaded(tmp_path)
    assert list(items) == ["fx_normal", "fx_empty", "fx_spell", "fx_unmatched", "fx_nospan"]
    assert {i: len(p) for i, p in pairs.items()} == {"fx_normal": 2, "fx_empty": 0, "fx_spell": 4, "fx_unmatched": 1,
                                                    "fx_nospan": 1}
    assert [(r["step"], r["n_in"], r["n_out"]) for r in log.rows] == [("view items", 5, 5), ("view pairs", 8, 8)]


def test_a_pair_record_of_an_item_the_view_does_not_hold_is_refused(tmp_path):
    folder = write_view(tmp_path)
    rows = [json.loads(line) for line in gzip.open(folder / "pairs.jsonl.gz", "rt")]
    rows[0]["item_id"] = "fx_ghost"
    with gzip.open(folder / "pairs.jsonl.gz", "wt") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    with pytest.raises(contract.ContractError, match="fx_ghost"):
        b2_check.read_view(folder, None, SPLIT, SCHEMA, contract.FilterLog())


def test_the_same_pairs_with_and_without_votes(tmp_path):
    items, pairs, _ = loaded(tmp_path)
    votes = votes_for(items, "fx_normal", "fx_spell", "fx_nospan")          # fx_unmatched has pairs and no votes
    out = b2_check.compare(items, pairs, votes, CFG, chunk=2)
    s = out["summary"]
    assert (s["items"], s["items_with_pairs"], s["pairs"], s["pairs_build"], s["pairs_tune"]) == (5, 4, 8, 6, 2)
    assert (s["items_with_votes"], s["items_without_votes"], s["pairs_with_votes"], s["pairs_without_votes"]) == (
        3, 2, 7, 1)                                                          # fx_empty and fx_unmatched: no table
    assert (s["items_pairs_equal_to_b"], s["items_pairs_differ_from_b"], s["items_pool_mismatch"]) == (5, 0, 0)
    by = {(r["stage"], r["feature"]): r for r in out["ledger"]}
    assert (by[("b2_with", "b_new_rate")]["n_missing"], by[("b2_without", "b_new_rate")]["n_missing"]) == (1, 8)
    assert by[("b2_without", "b_new_rate")]["status"] == "dropped"           # all NaN: never a zero
    assert (by[("b3_with", "rule_vote")]["n_missing"], by[("b3_without", "rule_vote")]["n_missing"]) == (1, 8)
    assert by[("b1", "new_first_start_frac")]["n_missing"] == 0              # A exports the supporting starts
    stages = {r["stage"] for r in out["ledger"]}
    assert stages == {"v2", "b1", "b2_with", "b2_without", "b3_with", "b3_without"}
    assert len([r for r in out["ledger"] if r["stage"] == "v2"]) == 58


def test_votes_change_only_the_columns_that_read_them(tmp_path):
    items, pairs, _ = loaded(tmp_path)
    out = b2_check.compare(items, pairs, votes_for(items, "fx_normal", "fx_spell", "fx_nospan"), CFG, chunk=3)
    rows = {r["feature"]: r for r in out["with_without"]}
    b_rules = {"rule_vote", "rule_both", "rule_either", "rule_only_a", "rule_only_b", "rule_neither"}
    assert {f for f, r in rows.items() if r["stage"] == "b3" and r["cells_gained_with_votes"]} == b_rules
    assert all(r["cells_differing_where_both_have_a_value"] == 0 for r in rows.values())
    assert rows["rule_rgr"]["n_missing_with"] == rows["rule_rgr"]["n_missing_without"] == 0
    assert rows["b_new_rate"]["cells_gained_with_votes"] == 7 and rows["b_new_rate"]["n_rows"] == 8
    assert out["summary"]["anomalies"] == 0


def test_a_vote_table_of_another_pool_is_counted_as_a_mismatch_and_not_joined(tmp_path):
    items, pairs, _ = loaded(tmp_path)
    votes = votes_for(items, "fx_normal", "fx_spell")
    votes["fx_spell"][0]["text"] = "Someone Else"                           # the votes' pool is not the item's
    out = b2_check.compare(items, pairs, votes, CFG, chunk=2)
    assert out["summary"]["items_pool_mismatch"] == 1 and out["summary"]["items_with_votes"] == 1
    assert out["summary"]["pairs_with_votes"] == 2


def test_the_tables_hold_counts_only(tmp_path):
    items, pairs, _ = loaded(tmp_path)
    out = b2_check.compare(items, pairs, votes_for(items, "fx_normal"), CFG, chunk=2)
    flat = repr(out)
    for secret in ("Ann Lee", "John Smith", "fx_spell", "gold"):
        assert secret not in flat
    assert all(isinstance(v, int) for v in out["summary"].values())


# -- second independent review (2026-12-18) --------------------------------------------------------------------

def test_the_summary_is_whole_counts_and_an_item_the_reference_refuses_is_counted(tmp_path):
    items, pairs, _ = loaded(tmp_path)
    out = b2_check.compare(items, pairs, votes_for(items, "fx_normal"), CFG, chunk=2)
    assert out["summary"] and all(isinstance(v, int) for v in out["summary"].values())
    broken = items["fx_spell"]["candidates"][0]
    broken.update(a_state=contract.UNAVAILABLE, a_score=None, a_l_yes=None, a_l_no=None, a_label_mass=None)
    out = b2_check.compare(items, pairs, votes_for(items, "fx_normal"), CFG, chunk=2)
    s = out["summary"]
    assert (s["items_refused_by_reference"], s["pairs_refused_by_reference"], s["pairs"]) == (1, 4, 4)
    assert s["anomalies"] == 1


def test_a_rate_outside_zero_to_one_and_an_inverted_interval_are_counted_also_without_pairs(tmp_path):
    items, pairs, _ = loaded(tmp_path)
    votes = votes_for(items, "fx_normal", "fx_nospan")
    votes["fx_normal"][0]["b_rate"] = 1.5
    votes["fx_nospan"][0].update(b_rate_low=0.9, b_rate_high=0.1)
    pairs["fx_nospan"] = []                                         # checked although the item has no pair
    s = b2_check.compare(items, pairs, votes, CFG, chunk=2)["summary"]
    assert (s["rates_outside_0_1"], s["intervals_inverted"]) == (1, 1) and s["anomalies"] >= 2
