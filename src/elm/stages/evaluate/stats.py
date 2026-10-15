"""The statistics of a paired comparison over papers: the mean difference, its two-sided permutation p
(random sign flips per author block, the unit of the split: the papers of one block keep their signs
together, so papers that share an author are not counted as independent; the observed statistic counts,
so p is never 0), a percentile bootstrap interval of the mean that resamples the same author blocks, the
shares of papers helped and hurt, and the Spearman rank correlation of two paired series (the proxy
check). Everything is seeded and runs in numpy; the interval level comes from base.yaml evaluate.ci_level
(no default here).
"""

from __future__ import annotations

import math

import numpy as np


def _clean(d) -> np.ndarray:
    x = np.asarray(d, dtype=float).reshape(-1)
    return x[~np.isnan(x)]


def paired_permutation(d, n_perm: int, seed: int, blocks=None) -> tuple[float, float]:
    """``(mean difference, p)``. The null is "the push is as likely to help as to hurt each author block":
    every resample flips the sign of whole blocks (``blocks`` = one id per difference; the papers of a block
    keep their signs together, plan v3 section 8), so a push that favours one common name across a block of
    366 papers counts once, not 366 times. Without blocks every paper is its own block (the per-paper test).
    p = the share of the ``n_perm`` resamples whose |mean| reaches the observed |mean|, the observed one
    counted (``(hits + 1) / (n_perm + 1)``). NaN differences are left out; NaN, NaN without any; the mean
    and 1.0 when every block sums to 0.

    Worked example: 30 papers of one block each gain 1 and 10 singletons gain 0. Per paper, almost no flip
    reaches the mean of 0.75 (p about 1 / (n_perm + 1)); per block, every flip gives |mean| = 0.75 (the
    singletons add 0), so p = 1: the evidence is one block, not 30 papers."""
    sums, counts = block_sums(d, blocks)
    if sums.size == 0:
        return math.nan, math.nan
    n = float(counts.sum())
    stat = float(sums.sum() / n)
    if np.all(sums == 0):
        return stat, 1.0
    rng = np.random.default_rng(seed)
    hits = 0
    chunk = max(1, min(n_perm, int(2_000_000 // max(1, sums.size))))
    done = 0
    while done < n_perm:
        k = min(chunk, n_perm - done)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(k, sums.size))
        hits += int((np.abs(signs @ sums / n) >= abs(stat) - 1e-12).sum())
        done += k
    return stat, (hits + 1) / (n_perm + 1)


def block_sums(d, blocks=None) -> tuple[np.ndarray, np.ndarray]:
    """``(sum of the differences, number of differences)`` per block, NaN differences left out. Without
    ``blocks`` (or with a NaN block id) every paper is its own block, so the resampling is over papers."""
    x = np.asarray(d, dtype=float).reshape(-1)
    b = np.arange(x.size) if blocks is None else np.asarray(blocks).reshape(-1)
    if b.size != x.size:
        raise ValueError(f"{b.size} block ids for {x.size} differences")
    keep = ~np.isnan(x)
    x, b = x[keep], b[keep]
    if b.dtype.kind == "f":
        b = np.where(np.isnan(b), np.arange(b.size) - b.size - 1, b)     # a missing id: a block of its own
    _, inverse = np.unique(b, return_inverse=True)
    n = int(inverse.max()) + 1 if x.size else 0
    return np.bincount(inverse, weights=x, minlength=n), np.bincount(inverse, minlength=n).astype(float)


def _resamples(n_units: int, n_boot: int, seed: int):
    """The bootstrap draws in chunks of about 2 million indexes: arrays [k, n_units] of unit indexes drawn
    with replacement (seeded: the same draws for the same seed and number of units)."""
    rng = np.random.default_rng(seed)
    chunk = max(1, min(n_boot, int(2_000_000 // max(1, n_units))))
    done = 0
    while done < n_boot:
        k = min(chunk, n_boot - done)
        yield rng.integers(0, n_units, size=(k, n_units))
        done += k


def _interval(values: list[np.ndarray], level: float) -> tuple[float, float]:
    """The two-sided percentile interval at ``level`` of the resampled values (NaN left out; NaN, NaN
    without any)."""
    x = np.concatenate(values) if values else np.empty(0)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return math.nan, math.nan
    lo, hi = np.quantile(x, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def bootstrap_ci(d, n_boot: int, seed: int, level: float, blocks=None) -> tuple[float, float]:
    """The percentile interval at ``level`` of the mean difference over ``n_boot`` resamples of the blocks
    (the author blocks of the split, ``blocks`` = one id per difference; the papers of a block are drawn
    together, the mean is over the papers drawn). Without blocks the papers are resampled."""
    sums, counts = block_sums(d, blocks)
    if sums.size == 0:
        return math.nan, math.nan
    return _interval([sums[idx].sum(axis=1) / counts[idx].sum(axis=1) for idx in _resamples(sums.size, n_boot, seed)], level)


def helped_hurt(d) -> tuple[float, float]:
    """The shares of papers whose difference is above 0 and below 0 (NaN without papers)."""
    x = _clean(d)
    if x.size == 0:
        return math.nan, math.nan
    return float((x > 0).mean()), float((x < 0).mean())


def average_ranks(v: np.ndarray) -> np.ndarray:
    """Ranks from 1, ties given the mean of the ranks they span."""
    order = np.argsort(v, kind="mergesort")
    s, ranks, i = v[order], np.empty(v.size), 0
    while i < v.size:
        j = i
        while j + 1 < v.size and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(x, y) -> float:
    """The Spearman rank correlation of two paired series (average ranks for ties; a pair with a NaN is
    left out; NaN with fewer than 2 pairs or when one side is constant)."""
    a, b = np.asarray(x, dtype=float).reshape(-1), np.asarray(y, dtype=float).reshape(-1)
    keep = ~(np.isnan(a) | np.isnan(b))
    a, b = a[keep], b[keep]
    if a.size < 2 or np.all(a == a[0]) or np.all(b == b[0]):
        return math.nan
    return float(np.corrcoef(average_ranks(a), average_ranks(b))[0, 1])
