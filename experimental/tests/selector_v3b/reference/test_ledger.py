"""B0: the feature ledger (requested, present, computed, missing, constant, fitted, dropped, with reasons and hashes)
and the guard that checks names, order, dimension and values where they reach fit and predict."""

import json
from pathlib import Path

import numpy as np
import pytest

from experimental.selector_v3b import adapter, contract, fixtures, sources
from experimental.selector_v3b.reference import ledger, v2_reference

GOLDEN = json.loads((Path(__file__).parent / "golden_v2_reference.json").read_text())
V2 = sources.load_config()["v2"]


class Recorder:
    """An estimator that keeps what reached it."""

    def fit(self, X, y):
        self.fit_X, self.fit_y = X.copy(), y.copy()
        return self

    def predict(self, X):
        self.predict_X = X.copy()
        return X.sum(axis=1)


def reference():
    items = [adapter.item_from_v2_bundle(r, fixtures.split(), **fixtures.VIEW)[0] for r in fixtures.bundle_rows()]
    pairs = [v2_reference.pairs(i, V2["max_challengers"], V2["allow_equal_frequency"]) for i in items]
    X, names, _ = v2_reference.matrix(items, pairs, "freq_a_path_span")
    return X, list(names)


def test_names_hash_depends_on_the_order():
    assert ledger.names_sha256(["a", "b"]) != ledger.names_sha256(["b", "a"])
    assert ledger.names_sha256(("a", "b")) == ledger.names_sha256(["a", "b"]) and len(ledger.names_sha256(["a"])) == 64


def test_the_report_tells_requested_present_computed_missing_constant_and_dropped_apart():
    X = np.array([[1.0, 5.0, np.nan, np.nan, 0.0],
                  [2.0, 5.0, np.nan, 3.0, 0.0],
                  [3.0, 5.0, np.nan, 4.0, 0.0]])
    names = ["new_a", "pool_size", "new_votes", "new_span", "old_filled"]
    filled = np.zeros_like(X, dtype=bool)
    filled[:, 4] = True
    rows = ledger.column_report(X, names, requested=[*names, "new_reverse"], groups={"a": ["new_a"]},
                                zero_filled=filled)
    by = {r["feature"]: r for r in rows}
    assert [r["feature"] for r in rows] == [*names, "new_reverse"]            # the requested order
    assert (by["new_a"]["status"], by["new_a"]["group"], by["new_a"]["n_missing"]) == ("fitted", "a", 0)
    assert (by["pool_size"]["constant"], by["pool_size"]["status"], by["pool_size"]["reason"]) == (
        True, "dropped", "constant")
    assert (by["new_votes"]["computed"], by["new_votes"]["status"], by["new_votes"]["reason"]) == (
        False, "dropped", "no value computed")
    assert (by["new_span"]["n_missing"], by["new_span"]["missing_rate"], by["new_span"]["status"]) == (
        1, pytest.approx(1 / 3), "fitted")
    assert (by["old_filled"]["n_zero_filled"], by["old_filled"]["constant"]) == (3, True)
    assert (by["new_reverse"]["present"], by["new_reverse"]["status"], by["new_reverse"]["reason"]) == (
        False, "dropped", "not in the matrix")
    assert by["new_a"]["variance"] == pytest.approx(np.var([1.0, 2.0, 3.0]))


def test_the_report_refuses_a_matrix_that_is_not_its_names():
    with pytest.raises(contract.ContractError, match="columns"):
        ledger.column_report(np.zeros((2, 3)), ["a", "b"], requested=["a", "b"])
    with pytest.raises(contract.ContractError, match="duplicate"):
        ledger.column_report(np.zeros((2, 2)), ["a", "a"], requested=["a"])
    with pytest.raises(contract.ContractError, match="not requested"):
        ledger.column_report(np.zeros((2, 2)), ["a", "b"], requested=["a"])


def test_the_manifest_keeps_the_fitted_columns_in_order_with_their_hash_and_the_dropped_with_reasons():
    X = np.array([[1.0, 5.0, 7.0], [2.0, 5.0, 9.0]])
    rows = ledger.column_report(X, ["new_a", "pool_size", "new_b"], requested=["new_a", "pool_size", "new_b"])
    man = ledger.manifest("demo", rows, drop=True)
    assert man["fitted"] == ["new_a", "new_b"] and man["dimension"] == 2
    assert man["names_sha256"] == ledger.names_sha256(["new_a", "new_b"])
    assert man["dropped"] == [{"feature": "pool_size", "reason": "constant"}]
    Xf, names = ledger.select(X, ["new_a", "pool_size", "new_b"], man)
    assert names == ["new_a", "new_b"] and Xf.tolist() == [[1.0, 7.0], [2.0, 9.0]]
    frozen = ledger.manifest("v2", rows, drop=False)                 # a frozen reference keeps every column
    assert frozen["fitted"] == ["new_a", "pool_size", "new_b"] and frozen["dropped"] == []


def test_the_58_reference_columns_reach_fit_and_predict_exactly_as_the_source_computed_them():
    X, names = reference()
    rows = ledger.column_report(X, names, requested=list(v2_reference.FEATURE_SETS["freq_a_path_span"]))
    man = ledger.manifest("freq_a_path_span", rows, drop=False)
    assert man["dimension"] == 58
    guard = ledger.Guarded(Recorder(), man)
    y = np.arange(X.shape[0], dtype=float)
    guard.fit(X, y, names)
    want = np.asarray(GOLDEN["matrices"]["freq_a_path_span"]["X"])
    np.testing.assert_array_equal(guard.estimator.fit_X, want)             # the known fixture reached the estimator
    out = guard.predict(X[:5], names)
    np.testing.assert_array_equal(guard.estimator.predict_X, want[:5])
    assert out.shape == (5,)
    assert guard.seen["fit"] == {"names_sha256": man["names_sha256"], "shape": [18, 58],
                                 "matrix_sha256": ledger.matrix_sha256(want)}
    assert guard.seen["predict"]["names_sha256"] == man["names_sha256"] and guard.seen["predict"]["shape"] == [5, 58]


@pytest.mark.parametrize("change, error", [
    (lambda X, n: (X, n[::-1]), "order"),
    (lambda X, n: (X[:, :-1], n[:-1]), "order"),
    (lambda X, n: (X[:, :-1], n), "columns"),
    (lambda X, n: (np.where(np.arange(X.size).reshape(X.shape) == 3, np.nan, X), n), "missing"),
    (lambda X, n: (np.where(np.arange(X.size).reshape(X.shape) == 3, np.inf, X), n), "infinite"),
])
def test_the_guard_refuses_another_order_a_gap_a_missing_or_an_infinite_value(change, error):
    X, names = reference()
    man = ledger.manifest("v2", ledger.column_report(X, names, requested=names), drop=False)
    guard = ledger.Guarded(Recorder(), man)
    Xb, nb = change(X, names)
    with pytest.raises(contract.ContractError, match=error):
        guard.fit(Xb, np.zeros(Xb.shape[0]), nb)
    guard.fit(X, np.zeros(X.shape[0]), names)
    with pytest.raises(contract.ContractError, match=error):
        guard.predict(Xb, nb)


def test_missing_values_pass_only_to_an_estimator_declared_to_take_them():
    X = np.array([[1.0, np.nan], [2.0, 3.0], [4.0, 5.0]])
    man = ledger.manifest("b", ledger.column_report(X, ["new_a", "new_b"], requested=["new_a", "new_b"]), drop=True)
    ledger.Guarded(Recorder(), man, takes_missing=True).fit(X, np.zeros(3), ["new_a", "new_b"])
    with pytest.raises(contract.ContractError, match="missing"):
        ledger.Guarded(Recorder(), man).fit(X, np.zeros(3), ["new_a", "new_b"])


def test_predict_before_fit_and_a_target_among_the_columns_are_refused():
    X, names = reference()
    man = ledger.manifest("v2", ledger.column_report(X, names, requested=names), drop=False)
    with pytest.raises(contract.ContractError, match="before fit"):
        ledger.Guarded(Recorder(), man).predict(X, names)
    with pytest.raises(contract.ContractError, match="target"):
        ledger.Guarded(Recorder(), man).fit(X, X[:, names.index("da")].copy(), names)
    with pytest.raises(contract.ContractError, match="rows"):
        ledger.Guarded(Recorder(), man).fit(X, np.zeros(3), names)


def test_a_forbidden_name_never_gets_into_a_manifest():
    X = np.array([[1.0, 2.0], [2.0, 5.0]])
    with pytest.raises(contract.ContractError, match="forbidden"):
        ledger.column_report(X, ["new_a", "gold_match"], requested=["new_a", "gold_match"])


def test_a_start_beyond_the_view_k_is_refused_as_a_future_prefix():
    ledger.check_prefix([7, 3, None], 8)                                    # None: the row used no start
    with pytest.raises(contract.ContractError, match="future prefix"):
        ledger.check_prefix([7, 8], 8)
