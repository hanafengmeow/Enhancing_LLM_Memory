"""The feature ledger: what was asked for, what is in the matrix, what was computed, what is missing or constant, what
is fitted and what is dropped and why, and a guard that checks the columns where they reach fit and predict (roadmap,
"Acceptance checks": requested, available, computed and fitted listed apart; ordered names and a hash captured at fit
and at predict; a failure on a gap, a duplicate, another order, a target among the columns, a future prefix).

    column_report   one row per requested feature
    manifest        the fitted columns in order with their hash, the dropped ones with their reasons
    select          the matrix cut to a manifest's fitted columns
    Guarded         an estimator behind the manifest: fit and predict check names, order, dimension and values
    check_prefix    no row may have used a start beyond its view's K

Worked example: requested (new_a, pool_size, new_votes); the matrix holds new_a = 1, 2, 3, pool_size = 5, 5, 5 and
new_votes all NaN -> new_a fitted; pool_size dropped, "constant"; new_votes dropped, "no value computed". A feature
that was requested and is not a column at all is dropped, "not in the matrix". A missing value is NaN and is counted;
it is never turned into 0 here, and it reaches only an estimator declared to take missing values.
"""

from __future__ import annotations

import copy
import hashlib
import json

import numpy as np

from .. import contract

FITTED, DROPPED = "fitted", "dropped"
NOT_IN_MATRIX, NOT_COMPUTED, CONSTANT = "not in the matrix", "no value computed", "constant"


def names_sha256(names) -> str:
    """sha256 of the ordered names (compact JSON)."""
    return hashlib.sha256(json.dumps(list(names), separators=(",", ":")).encode("utf-8")).hexdigest()


def matrix_sha256(X) -> str:
    """sha256 of a matrix's shape and its float64 values in row order."""
    X = np.ascontiguousarray(np.asarray(X, dtype=np.float64))
    return hashlib.sha256(json.dumps(list(X.shape)).encode("utf-8") + X.tobytes()).hexdigest()


def _check_matrix(X: np.ndarray, names: list[str]) -> None:
    contract.check_feature_names(names)
    if X.ndim != 2 or X.shape[1] != len(names):
        raise contract.ContractError(f"a matrix of shape {X.shape} for {len(names)} names: columns and names differ")


def column_report(X: np.ndarray, names, requested, groups: dict | None = None,
                  zero_filled: np.ndarray | None = None) -> list[dict]:
    """One row per requested feature, in the requested order: its group, whether it is a column (present), whether any
    value was computed, its missing count and rate (NaN), the cells an upstream step filled with 0 for an unavailable
    signal (``zero_filled``, a bool array like X; None when not known), its variance over the computed values, whether
    it is constant, and its status with the reason. Refuses a matrix that is not its names, duplicate or forbidden
    names, and a column nobody requested."""
    X, names, requested = np.asarray(X, dtype=np.float64), list(names), list(requested)
    _check_matrix(X, names)
    contract.check_feature_names(requested)
    extra = [n for n in names if n not in requested]
    if extra:
        raise contract.ContractError(f"column(s) {extra[:5]} are in the matrix and were not requested")
    if zero_filled is not None and zero_filled.shape != X.shape:
        raise contract.ContractError(f"zero_filled has shape {zero_filled.shape}, the matrix {X.shape}")
    group_of = {n: g for g, members in (groups or {}).items() for n in members}
    rows = []
    for name in requested:
        row = {"feature": name, "group": group_of.get(name), "requested": True, "present": name in names,
               "computed": False, "n_rows": int(X.shape[0]), "n_missing": None, "missing_rate": None,
               "n_zero_filled": None, "variance": None, "constant": None, "status": DROPPED, "reason": NOT_IN_MATRIX}
        if row["present"]:
            col = X[:, names.index(name)]
            if np.isinf(col).any():
                raise contract.ContractError(f"feature {name}: an infinite value")
            seen = col[~np.isnan(col)]
            row.update(computed=bool(seen.size), n_missing=int(col.size - seen.size),
                       missing_rate=float((col.size - seen.size) / col.size) if col.size else None,
                       n_zero_filled=None if zero_filled is None else int(zero_filled[:, names.index(name)].sum()),
                       variance=float(np.var(seen)) if seen.size else None,
                       constant=bool(seen.size and np.all(seen == seen[0])))
            row["status"], row["reason"] = ((DROPPED, NOT_COMPUTED) if not seen.size else
                                            (DROPPED, CONSTANT) if row["constant"] else (FITTED, None))
        rows.append(row)
    return rows


class RunningReport:
    """column_report for a matrix that arrives in chunks: the same rows from running counts, sums and extremes (the
    variance from the sums, so equal up to rounding). ``add`` refuses a chunk that is not the names' columns or holds
    an infinite value."""

    def __init__(self, names, track_zero_filled: bool = False) -> None:
        self.names = list(names)
        contract.check_feature_names(self.names)
        d = len(self.names)
        self.n, self.seen = 0, np.zeros(d, dtype=np.int64)
        self.total, self.squares = np.zeros(d), np.zeros(d)
        self.low, self.high = np.full(d, np.inf), np.full(d, -np.inf)
        self.filled = np.zeros(d, dtype=np.int64) if track_zero_filled else None

    def add(self, X, zero_filled=None) -> None:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != len(self.names):
            raise contract.ContractError(f"a chunk of shape {X.shape} for {len(self.names)} names: columns and names "
                                         "differ")
        if np.isinf(X).any():
            raise contract.ContractError("an infinite value among the features")
        has = ~np.isnan(X)
        values = np.where(has, X, 0.0)
        self.n += X.shape[0]
        self.seen += has.sum(axis=0)
        self.total += values.sum(axis=0)
        self.squares += (values * values).sum(axis=0)
        self.low = np.minimum(self.low, np.where(has, X, np.inf).min(axis=0, initial=np.inf))
        self.high = np.maximum(self.high, np.where(has, X, -np.inf).max(axis=0, initial=-np.inf))
        if self.filled is not None:
            if zero_filled is None or zero_filled.shape != X.shape:
                raise contract.ContractError("this report tracks zero-filled cells: every chunk needs its mask")
            self.filled += zero_filled.sum(axis=0)

    def rows(self, requested, groups: dict | None = None) -> list[dict]:
        requested = list(requested)
        contract.check_feature_names(requested)
        extra = [n for n in self.names if n not in requested]
        if extra:
            raise contract.ContractError(f"column(s) {extra[:5]} are in the matrix and were not requested")
        group_of = {n: g for g, members in (groups or {}).items() for n in members}
        out = []
        for name in requested:
            row = {"feature": name, "group": group_of.get(name), "requested": True, "present": name in self.names,
                   "computed": False, "n_rows": int(self.n), "n_missing": None, "missing_rate": None,
                   "n_zero_filled": None, "variance": None, "constant": None, "status": DROPPED,
                   "reason": NOT_IN_MATRIX}
            if row["present"]:
                j = self.names.index(name)
                seen = int(self.seen[j])
                mean = self.total[j] / seen if seen else 0.0
                constant = bool(seen and self.low[j] == self.high[j])
                row.update(computed=bool(seen), n_missing=int(self.n - seen),
                           missing_rate=float((self.n - seen) / self.n) if self.n else None,
                           n_zero_filled=None if self.filled is None else int(self.filled[j]),
                           variance=(0.0 if constant else max(0.0, float(self.squares[j] / seen - mean * mean)))
                           if seen else None, constant=constant)
                row["status"], row["reason"] = ((DROPPED, NOT_COMPUTED) if not seen else
                                                (DROPPED, CONSTANT) if constant else (FITTED, None))
            out.append(row)
        return out


def exclude(report: list[dict], names, reason: str) -> None:
    """Mark the named columns of a report dropped for ``reason`` (a control that may be reported and never fitted),
    whatever their values; a later ``manifest(..., drop=True)`` leaves them out."""
    names = set(names)
    for row in report:
        if row["feature"] in names:
            row["status"], row["reason"] = DROPPED, reason


def manifest(feature_set: str, report: list[dict], drop: bool) -> dict:
    """The fitted columns of a report, in its order. ``drop`` False is for a frozen reference: every present column
    stays, constant or not (a column that is not in the matrix cannot stay and is refused)."""
    if not drop:
        absent = [r["feature"] for r in report if not r["present"]]
        if absent:
            raise contract.ContractError(f"{feature_set}: frozen columns {absent[:5]} are not in the matrix")
    fitted = [r["feature"] for r in report if r["status"] == FITTED or not drop]
    return {"schema": contract.SCHEMA, "feature_set": feature_set, "requested": [r["feature"] for r in report],
            "fitted": fitted, "dimension": len(fitted), "names_sha256": names_sha256(fitted),
            "dropped": [{"feature": r["feature"], "reason": r["reason"]} for r in report if r["feature"] not in fitted]}


def select(X: np.ndarray, names, man: dict) -> tuple[np.ndarray, list[str]]:
    """``(X cut to the manifest's fitted columns, in the manifest's order, their names)``."""
    names = list(names)
    missing = [n for n in man["fitted"] if n not in names]
    if missing:
        raise contract.ContractError(f"{man['feature_set']}: fitted column(s) {missing[:5]} are not in the matrix")
    return np.asarray(X, dtype=np.float64)[:, [names.index(n) for n in man["fitted"]]], list(man["fitted"])


def check_prefix(max_start_used, k: int) -> None:
    """Refuses a row whose features read a start index of ``k`` or beyond (None: the row read no start)."""
    late = [s for s in max_start_used if s is not None and s >= k]
    if late:
        raise contract.ContractError(f"future prefix: {len(late)} row(s) read a start beyond a K={k} view "
                                     f"(largest {max(late)})")


def identical_columns(X, names) -> list[tuple[str, str]]:
    """The pairs of non-constant columns that hold the same values under two names (missing values in the same
    rows), in column order. Reported, not refused: a frozen reference may hold such a pair on a small sample."""
    X, names = np.asarray(X, dtype=np.float64), list(names)
    live = [j for j in range(X.shape[1]) if np.unique(X[:, j][~np.isnan(X[:, j])]).size > 1]
    return [(names[a], names[b]) for i, a in enumerate(live) for b in live[i + 1:]
            if np.array_equal(X[:, a], X[:, b], equal_nan=True)]


class Guarded:
    """An estimator that only ever sees the manifest's columns: ``fit(X, y, names)`` and ``predict(X, names)`` refuse
    other names or another order, another dimension, a forbidden name, an infinite value, a missing value (unless the
    estimator is declared to take them), a fit on fewer than two rows, a target with a missing or infinite value, a
    target that is one of the columns or a rescaled copy of one, and a predict before fit. ``seen`` keeps the hash of
    the names that arrived, the shape and the matrix hash of each call; ``identical_columns`` the pairs of columns
    with the same values at fit. The manifest is checked against its own hash and copied when the guard is made."""

    def __init__(self, estimator, man: dict, takes_missing: bool = False) -> None:
        if man["names_sha256"] != names_sha256(man["fitted"]) or man["dimension"] != len(man["fitted"]):
            raise contract.ContractError(f"{man['feature_set']}: the manifest's names_sha256 or dimension is not "
                                         "its fitted names'")
        self.estimator, self.takes_missing = estimator, takes_missing
        self.manifest = copy.deepcopy(man)              # the guard's own copy: a later change of the caller's is not seen
        self.seen: dict[str, dict] = {}
        self.identical_columns: list[list[str]] = []    # of the matrix that reached fit (identical_columns)

    def _check(self, X: np.ndarray, names) -> np.ndarray:
        X, names = np.asarray(X, dtype=np.float64), list(names)
        if X.ndim != 2 or X.shape[1] != len(names):
            raise contract.ContractError(f"a matrix of shape {X.shape} for {len(names)} names: columns and names differ")
        contract.check_feature_names(names)
        if names != self.manifest["fitted"]:
            first = next((i for i, (a, b) in enumerate(zip(names, self.manifest["fitted"])) if a != b),
                         min(len(names), self.manifest["dimension"]))
            raise contract.ContractError(f"the names are not the manifest's, in order: {len(names)} names for "
                                         f"{self.manifest['dimension']}, first difference at column {first}")
        if np.isinf(X).any():
            raise contract.ContractError("an infinite value among the features")
        if not self.takes_missing and np.isnan(X).any():
            raise contract.ContractError(f"{int(np.isnan(X).sum())} missing value(s) for an estimator that takes none")
        return X

    def _note(self, call: str, X: np.ndarray, names) -> None:
        self.seen[call] = {"names_sha256": names_sha256(names), "shape": list(X.shape),    # of what arrived
                           "matrix_sha256": matrix_sha256(X)}

    @staticmethod
    def _target_like(X: np.ndarray, y: np.ndarray, names) -> list[str]:
        """The columns that are the target or a rescaled copy of it (equal, or perfectly correlated on the rows
        where the column has a value)."""
        out = []
        for j, name in enumerate(names):
            col, seen = X[:, j], ~np.isnan(X[:, j])
            if np.array_equal(col, y, equal_nan=True):
                out.append(name)
            elif seen.sum() >= 3 and np.ptp(col[seen]) > 0 and np.ptp(y[seen]) > 0 \
                    and abs(np.corrcoef(col[seen], y[seen])[0, 1]) >= 1.0 - 1e-9:
                out.append(name)
        return out

    def fit(self, X, y, names):
        X = self._check(X, names)
        y = np.asarray(y, dtype=np.float64)
        if y.shape != (X.shape[0],):
            raise contract.ContractError(f"{X.shape[0]} rows of features for a target of shape {y.shape}")
        if X.shape[0] < 2:
            raise contract.ContractError(f"a fit on {X.shape[0]} rows: nothing can be checked on fewer than two")
        if not np.isfinite(y).all():
            raise contract.ContractError("the target holds a missing or an infinite value")
        same = self._target_like(X, y, list(names))
        if same:
            raise contract.ContractError(f"the target, or a rescaled copy of it, is among the features: {same}")
        self._note("fit", X, names)
        self.identical_columns = [list(p) for p in identical_columns(X, names)]
        self.estimator.fit(X, y)
        return self

    def predict(self, X, names):
        if "fit" not in self.seen:
            raise contract.ContractError("predict before fit")
        X = self._check(X, names)
        self._note("predict", X, names)
        return self.estimator.predict(X)
