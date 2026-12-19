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


def exclude(report: list[dict], names, reason: str) -> None:
    """Mark the named columns of a report dropped for ``reason`` (a control that may be reported and never fitted),
    whatever their values; a later ``manifest(..., drop=True)`` leaves them out."""
    names = set(names)
    for row in report:
        if row["feature"] in names:
            row["status"], row["reason"] = DROPPED, reason


def _parts(parts, n_rows: int) -> None:
    """Refuses a fit on rows that are not build rows of the paper task; ``parts`` is one (task, part) for all rows or
    one per row."""
    rows = [tuple(parts)] if len(parts) == 2 and isinstance(parts[0], str) else [tuple(p) for p in parts]
    if len(rows) not in (1, n_rows):
        raise contract.ContractError(f"{len(rows)} (task, part) entries for {n_rows} rows")
    for task, part in set(rows):
        contract.check_trainable_part(task, part, "a fit on rows")


def manifest(feature_set: str, report: list[dict], drop: bool) -> dict:
    """The fitted columns of a report, in its order. ``drop`` False is for a frozen reference: every present column
    stays, constant or not (a column that is not in the matrix cannot stay and is refused)."""
    if not drop:
        absent = [r["feature"] for r in report if not r["present"]]
        if absent:
            raise contract.ContractError(f"{feature_set}: frozen columns {absent[:5]} are not in the matrix")
    fitted = [r["feature"] for r in report if r["status"] == FITTED or not drop]
    contract.check_fit_names(fitted)                    # a control-only column is in no manifest, whoever builds it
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
    X, names = np.ascontiguousarray(np.asarray(X, dtype=np.float64).T), list(names)      # one row a column
    X = np.where(np.isnan(X), np.nan, X)                                                # one bit pattern for missing
    seen: dict[bytes, list[int]] = {}
    for j in range(X.shape[0]):
        col = X[j]
        if np.unique(col[~np.isnan(col)]).size > 1:                                     # constant columns are not pairs
            seen.setdefault(hashlib.sha256(col.tobytes()).digest(), []).append(j)
    return sorted(((names[a], names[b]) for group in seen.values() for i, a in enumerate(group) for b in group[i + 1:]),
                  key=lambda pair: (names.index(pair[0]), names.index(pair[1])))


class Guarded:
    """An estimator that only ever sees the manifest's columns and is fitted on paper build rows only (``parts``: the
    rows' (task, part), one for all or one a row): ``fit(X, y, names, parts)`` and ``predict(X, names)`` refuse
    other names or another order, another dimension, a forbidden name, an infinite value, a missing value (unless the
    estimator is declared to take them), a fit on fewer than two rows, a target with a missing or infinite value, a
    target that is one of the columns or a rescaled copy of one, and a predict before fit. ``seen`` keeps the hash of
    the names that arrived, the shape and the matrix hash of each call; ``identical_columns`` the pairs of columns
    with the same values at fit. The manifest is checked against its own hash and copied when the guard is made."""

    def __init__(self, estimator, man: dict, takes_missing: bool = False) -> None:
        contract.check_fit_names(man["fitted"])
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
        """The columns that are the target (equal to it) or a rescaled copy of it (perfectly correlated on the rows
        where the column has a value, when both take at least three values: two-valued indicators agree or
        disagree with a two-valued target by chance on few rows). A constant target is like no column."""
        out = []
        if np.ptp(y) == 0:
            return out
        for j, name in enumerate(names):
            col, seen = X[:, j], ~np.isnan(X[:, j])
            if np.array_equal(col, y, equal_nan=True):
                out.append(name)
            elif np.unique(col[seen]).size >= 3 and np.unique(y[seen]).size >= 3 \
                    and abs(np.corrcoef(col[seen], y[seen])[0, 1]) >= 1.0 - 1e-9:
                out.append(name)
        return out

    def fit(self, X, y, names, parts):
        X = self._check(X, names)
        _parts(parts, X.shape[0])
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
