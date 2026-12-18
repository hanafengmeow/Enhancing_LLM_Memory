"""The small-sample check's tables, on the synthetic papers: the three feature sets over the same pairs, the ledger of
every column, the manifests, and the comparison with the V2 source when it is on this machine."""

import pytest

from experimental.selector_v3b import adapter, contract, fixtures, smoke, sources
from experimental.selector_v3b.reference import v2_source

CFG = sources.load_config()


def items() -> list[dict]:
    return [adapter.item_from_v2_bundle(r, fixtures.split(), **fixtures.VIEW)[0] for r in fixtures.bundle_rows()]


def test_the_three_stages_share_the_pairs_and_every_column_has_one_ledger_row():
    out = smoke.feature_tables(items(), CFG)
    assert (out["n_items"], out["n_items_with_pairs"], out["n_pairs"]) == (5, 3, 18)
    stages = {s: [r for r in out["ledger"] if r["stage"] == s] for s in ("v2", "b1", "b3")}
    assert (len(stages["v2"]), len(stages["b1"])) == (58, 94)
    assert len(stages["b3"]) == len(out["manifests"]["b3"]["requested"]) == 28
    names = [r["feature"] for r in out["ledger"]]
    assert len(names) == len(set(names))                                   # no column twice across the stages
    contract.check_feature_names(names)
    assert all(r["group"] for r in out["ledger"])                          # every column belongs to a group


def test_the_frozen_reference_keeps_all_58_and_the_new_stages_drop_with_reasons():
    out = smoke.feature_tables(items(), CFG)
    assert out["manifests"]["v2"]["dimension"] == 58 and out["manifests"]["v2"]["dropped"] == []
    by = {r["feature"]: r for r in out["ledger"]}
    assert by["new_span_logp_mean_max"]["n_zero_filled"] == 1              # Eve Fox's span, zero-filled by V2
    assert (by["old_span_token_count"]["status"], by["old_span_token_count"]["reason"]) == (
        "dropped", "no value computed")
    assert (by["rule_vote"]["status"], by["rule_vote"]["reason"]) == ("dropped", "no value computed")   # no B here
    assert (by["rule_greedy"]["status"], by["rule_greedy"]["reason"]) == ("dropped", "constant")
    dropped = {d["feature"] for d in out["manifests"]["b3"]["dropped"]}
    assert {"rule_vote", "rule_both", "rule_either", "rule_only_a", "rule_only_b", "rule_neither"} <= dropped
    for man in out["manifests"].values():
        assert len(man["names_sha256"]) == 64 and man["dimension"] == len(man["fitted"])


def test_the_tables_hold_counts_only_never_a_name_a_label_or_an_id():
    out = smoke.feature_tables(items(), CFG)
    flat = repr(out)
    for secret in ("Ann Lee", "Dee Roe", "p-basic", "gold"):
        assert secret not in flat


def test_no_items_give_empty_tables_not_an_error():
    out = smoke.feature_tables([], CFG)
    assert (out["n_items"], out["n_pairs"]) == (0, 0)
    assert all(r["status"] == "dropped" for r in out["ledger"])


def test_the_parity_table_compares_the_copy_with_the_source_run_on_the_same_rows():
    usable, reason = v2_source.state()
    if not usable:
        pytest.skip(reason)
    rows = smoke.parity(fixtures.bundle_rows(), items(), CFG)
    assert [r["feature_set"] for r in rows] == ["freq_a", "freq_a_path", "freq_a_path_span"]
    assert all((r["pairs_identical"], r["names_identical"], r["n_cells_differing"], r["max_abs_difference"]) ==
               (True, True, 0, 0.0) for r in rows)
    assert [(r["n_pairs"], r["n_columns"]) for r in rows] == [(18, 22), (18, 41), (18, 58)]
