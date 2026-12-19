"""The ledger's column report for a matrix that arrives in chunks (a cell has hundreds of thousands of pairs, too
many rows to hold at once): the same rows as ledger.column_report from running counts, sums and extremes."""

from __future__ import annotations

import numpy as np

from .. import contract
from .ledger import CONSTANT, DROPPED, FITTED, NOT_COMPUTED, NOT_IN_MATRIX


class RunningReport:
    """ledger.column_report for a matrix that arrives in chunks. The variance comes from sums of deviations from each
    column's first value, so it stays exact to rounding also when the values are large beside their spread. ``add``
    refuses a chunk that is not the names' columns or holds an infinite value."""

    def __init__(self, names, track_zero_filled: bool = False) -> None:
        self.names = list(names)
        contract.check_feature_names(self.names)
        d = len(self.names)
        self.n, self.seen = 0, np.zeros(d, dtype=np.int64)
        self.total, self.squares, self.origin = np.zeros(d), np.zeros(d), np.full(d, np.nan)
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
        first = np.where(has.any(axis=0), X[np.argmax(has, axis=0), np.arange(X.shape[1])], np.nan) if X.shape[0] \
            else np.full(X.shape[1], np.nan)
        self.origin = np.where(np.isnan(self.origin), first, self.origin)         # each column's first value seen
        values = np.where(has, X - np.where(np.isnan(self.origin), 0.0, self.origin), 0.0)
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
