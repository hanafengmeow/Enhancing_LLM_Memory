"""The guard and the ledger after the second independent review (2026-12-18): control-only columns never reach a
fit, a fit says which rows it is on, few rows do not cause false refusals, and the running report keeps its variance
when the values are large."""

import numpy as np
import pytest

from experimental.selector_v3b import contract, sources
from experimental.selector_v3b.reference import ledger
from experimental.selector_v3b.reference.running import RunningReport
from experimental.selector_v3b.rules import indicators

CFG = sources.load_config()
CUTS = list(indicators.control_only(CFG["b3"]))


class Keep:
    def fit(self, X, y):
        self.X = X.copy()
        return self

    def predict(self, X):
        return X.sum(axis=1)


def manifest_of(X, names, drop=True):
    return ledger.manifest("t", ledger.column_report(X, names, requested=names), drop=drop)


def test_a_control_only_column_is_refused_by_every_manifest_and_by_the_guard():
    names = ["new_a", *CUTS]
    X = np.random.default_rng(0).normal(size=(12, len(names)))
    assert contract.control_only_names(names) == CUTS
    for drop in (True, False):                            # no caller has to remember to exclude them
        with pytest.raises(contract.ContractError, match="control only"):
            manifest_of(X, names, drop=drop)
    report = ledger.column_report(X, names, requested=names)
    ledger.exclude(report, CUTS, "historical control only")
    man = ledger.manifest("t", report, drop=True)
    assert man["fitted"] == ["new_a"]
    forged = {**man, "fitted": names, "dimension": len(names), "names_sha256": ledger.names_sha256(names)}
    with pytest.raises(contract.ContractError, match="control only"):
        ledger.Guarded(Keep(), forged)


def test_a_fit_names_its_rows_and_only_paper_build_rows_are_fitted_on():
    X = np.random.default_rng(1).normal(size=(6, 2))
    man = manifest_of(X, ["new_a", "new_b"])
    y = np.arange(6.0)
    ledger.Guarded(Keep(), man).fit(X, y, ["new_a", "new_b"], contract.TRAINABLE)
    ledger.Guarded(Keep(), man).fit(X, y, ["new_a", "new_b"], [contract.TRAINABLE] * 6)
    for parts, error in ((("popqa", "transfer"), "never fitted"), (("starts_choice", "tune"), "tune"),
                         ([contract.TRAINABLE] * 5 + [("starts_choice", "tune")], "tune"),
                         ([contract.TRAINABLE] * 5, "rows")):
        with pytest.raises(contract.ContractError, match=error):
            ledger.Guarded(Keep(), man).fit(X, y, ["new_a", "new_b"], parts)
    with pytest.raises(TypeError):
        ledger.Guarded(Keep(), man).fit(X, y, ["new_a", "new_b"])          # no fit without saying what the rows are


def test_indicator_columns_on_few_rows_are_not_mistaken_for_the_target():
    y = np.array([1.0, 0.0, 1.0, 1.0, 0.0])
    X = np.column_stack([1.0 - y, np.array([0.0, 0.0, 1.0, 1.0, 0.0]), np.array([0.3, 0.1, 0.9, 0.2, 0.5])])
    names = ["rule_x", "rule_z", "new_a"]
    ledger.Guarded(Keep(), manifest_of(X, names)).fit(X, y, names, contract.TRAINABLE)      # the complement: chance
    X[:, 1] = y                                                                              # the label itself
    with pytest.raises(contract.ContractError, match="target"):
        ledger.Guarded(Keep(), manifest_of(X, names)).fit(X, y, names, contract.TRAINABLE)


def test_a_constant_target_is_no_reason_to_refuse_a_constant_column():
    X = np.column_stack([np.zeros(5), np.arange(5.0)])
    man = ledger.manifest("t", ledger.column_report(X, ["rule_x", "new_a"], requested=["rule_x", "new_a"]), drop=False)
    ledger.Guarded(Keep(), man).fit(X, np.zeros(5), ["rule_x", "new_a"], contract.TRAINABLE)


def test_the_running_variance_survives_values_far_from_zero():
    col = 1e8 + np.array([0.1, 0.2, 0.3])
    X = np.column_stack([col, np.array([1.0, 2.0, 4.0])])
    running = RunningReport(["new_a", "new_b"])
    running.add(X[:2])
    running.add(X[2:])
    rows = running.rows(requested=["new_a", "new_b"])
    assert rows[0]["variance"] == pytest.approx(np.var(col), rel=1e-6) and rows[0]["variance"] > 0.006
    assert rows[1]["variance"] == pytest.approx(np.var([1.0, 2.0, 4.0]))


def test_identical_columns_are_found_by_content_on_a_wide_matrix_quickly():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(20000, 120))
    X[:, 77] = X[:, 3]
    X[5, 40] = np.nan
    X[:, 41] = X[:, 40]
    names = [f"new_c{i}" for i in range(120)]
    assert ledger.identical_columns(X, names) == [("new_c3", "new_c77"), ("new_c40", "new_c41")]
