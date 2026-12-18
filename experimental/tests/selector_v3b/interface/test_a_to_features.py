"""A's export at b9718da0 through the adapter to the feature matrices: the V2 reference (58), B1 (94) and B3 (28)
on A's own pairs, an estimator behind the guard, and what happens when A's records hold no path signal or no A
readout: the missing part is refused or NaN by name, never filled."""

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from experimental.selector_v3b import contract, signals, sources
from experimental.selector_v3b.interface import a_records
from experimental.selector_v3b.reference import ledger, v2_reference
from experimental.selector_v3b.rules import indicators

HERE = Path(__file__).parent
CFG = sources.load_config()
GOLDEN = json.loads((HERE / "a_records_golden.json").read_text())


def a_items() -> list[dict]:
    return [json.loads(line) for line in (HERE / "a_fixtures_for_b.jsonl").read_text().splitlines()]


def adapted() -> dict:
    items, outside, report = a_records.items_from_a_items(a_items())
    return {"items": {i["item_id"]: i for i in items}, "outside": outside, "report": report}


def a_candidates(item_id: str) -> list[dict]:
    return copy.deepcopy([r for r in GOLDEN["candidate_records"] if r["item_id"] == item_id])


def a_pairs(item_id: str) -> list[dict]:
    return copy.deepcopy([r for r in GOLDEN["pair_records"] if r["item_id"] == item_id])


def all_pairs(items: dict) -> list[list[dict]]:
    return [a_records.pairs_from_a_pair_records(a_pairs(i), item) for i, item in items.items()]


def test_as_pairs_are_the_pairs_b_builds_from_as_items():
    v2 = CFG["v2"]
    items = adapted()["items"]
    for item, from_a in zip(items.values(), all_pairs(items)):
        assert from_a == v2_reference.pairs(item, v2["max_challengers"], v2["allow_equal_frequency"])
    assert sum(len(p) for p in all_pairs(items)) == len(GOLDEN["pair_records"]) == 8


def test_as_real_export_reaches_every_feature_matrix_and_an_estimator():
    items = adapted()["items"]
    its, pairs = list(items.values()), all_pairs(items)
    xv, nv, keys = v2_reference.matrix(its, pairs, "freq_a_path_span")
    xs, ns, keys_b1, used = signals.pair_matrix(its, pairs, CFG["b1"])
    xr = np.vstack([indicators.pair_indicators(i, p, CFG["b3"], None)[0] for i, p in zip(its, pairs)])
    assert keys == keys_b1 and xv.shape == (8, 58) and xs.shape == (8, 94) and xr.shape == (8, 28)
    assert np.isfinite(xv).all()
    names = dict(zip(ns, xs.T))
    assert not np.isnan(names["new_first_start_frac"]).any()               # A exports the supporting starts
    assert not np.isnan(names["d_freq_frac_p50"]).any()
    assert np.isnan(names["new_span_token_count"]).all()                   # A exports no span token count
    ledger.check_prefix(used, 8)
    report = ledger.column_report(xv, list(nv), requested=list(nv))
    guard = ledger.Guarded(type("Keep", (), {"fit": lambda self, X, y: setattr(self, "X", X.copy())})(),
                           ledger.manifest("freq_a_path_span", report, drop=False))
    guard.fit(xv, np.arange(8.0), list(nv))
    np.testing.assert_array_equal(guard.estimator.X, xv)
    by_pair = {(k[5], k[6], k[7]): row for k, row in zip(keys, xv)}
    row = dict(zip(nv, by_pair[("fx_normal", 1, 3)]))                      # Wrong One (1 of 8) <- Bo Park (4 of 8)
    assert (row["old_freq_frac"], row["new_freq_frac"], row["old_a"], row["new_a"]) == (1 / 8, 4 / 8, -1.2, 3.1)


def test_records_without_path_signals_give_the_22_columns_and_refuse_the_rest_by_name():
    item, _ = a_records.item_from_a_candidate_records(a_candidates("fx_spell"), "J. Smith; Other Wrong", "stop")
    pairs = a_records.pairs_from_a_pair_records(a_pairs("fx_spell"), item)
    x, names, _ = v2_reference.matrix([item], [pairs], "freq_a")
    assert x.shape == (4, 22) and np.isfinite(x).all()
    for feature_set in ("freq_a_path", "freq_a_path_span"):
        with pytest.raises(contract.ContractError, match="not exported"):
            v2_reference.matrix([item], [pairs], feature_set)
    with pytest.raises(contract.ContractError, match="not exported"):       # the top ten are ordered by a path signal
        v2_reference.pairs(item, CFG["v2"]["max_challengers"], CFG["v2"]["allow_equal_frequency"])
    xs, ns, _, _ = signals.pair_matrix([item], [pairs], CFG["b1"])
    cols = dict(zip(ns, xs.T))
    assert np.isnan(cols["new_path_fsum_max"]).all() and not np.isnan(cols["new_a_l_yes"]).any()


def test_an_unavailable_a_readout_is_nan_in_b1_and_refused_by_the_reference_not_filled():
    rows = a_items()
    rows[0]["options"][2].update(signal_state="unavailable", score=None, l_yes=None, l_no=None, label_mass=None)
    items, _, _ = a_records.items_from_a_items(rows)
    item = items[0]
    pair = [{**{k: item[k] for k in contract.ITEM_KEY}, "incumbent_slot": 1, "candidate_id": 3}]
    xs, ns, _, _ = signals.pair_matrix([item], [pair], CFG["b1"])
    assert math.isnan(dict(zip(ns, xs[0]))["new_a_l_yes"])
    with pytest.raises(contract.ContractError, match="needs A"):
        v2_reference.matrix([item], [pair], "freq_a")
