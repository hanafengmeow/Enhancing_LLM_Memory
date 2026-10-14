"""The statistics of a paired comparison over papers: the mean difference, its two-sided permutation p
(random sign flips of the per-paper differences; the observed statistic counts, so p is never 0), a
percentile bootstrap interval of the mean, the rank of a value among controls, and the shares of papers
helped and hurt. Everything is seeded and runs in numpy.
"""

from __future__ import annotations

import math

import numpy as np

CI_LEVEL = 0.95


def _clean(d) -> np.ndarray:
    x = np.asarray(d, dtype=float).reshape(-1)
    return x[~np.isnan(x)]


def paired_permutation(d, n_perm: int, seed: int) -> tuple[float, float]:
    """``(mean difference, p)``: the share of sign-flipped resamples whose |mean| reaches the observed
    |mean|, with the observed one counted (``(hits + 1) / (n_perm + 1)``). NaN differences are left out;
    NaN, NaN without any; mean, 1.0 when every difference is 0."""
    x = _clean(d)
    if x.size == 0:
        return math.nan, math.nan
    stat = float(x.mean())
    if np.all(x == 0):
        return stat, 1.0
    rng = np.random.default_rng(seed)
    hits = 0
    chunk = max(1, min(n_perm, int(2_000_000 // max(1, x.size))))
    done = 0
    while done < n_perm:
        k = min(chunk, n_perm - done)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(k, x.size))
        hits += int((np.abs(signs @ x / x.size) >= abs(stat) - 1e-12).sum())
        done += k
    return stat, (hits + 1) / (n_perm + 1)


def bootstrap_ci(d, n_boot: int, seed: int, level: float = CI_LEVEL) -> tuple[float, float]:
    """The percentile interval of the mean difference over ``n_boot`` resamples of the papers."""
    x = _clean(d)
    if x.size == 0:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    chunk = max(1, min(n_boot, int(2_000_000 // max(1, x.size))))
    done = 0
    while done < n_boot:
        k = min(chunk, n_boot - done)
        idx = rng.integers(0, x.size, size=(k, x.size))
        means[done:done + k] = x[idx].mean(axis=1)
        done += k
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def rank_among(value: float, others) -> int:
    """How many of ``others`` reach ``value`` (0 = the value beats them all); NaNs are left out."""
    o = _clean(others)
    return int((o >= value).sum()) if not math.isnan(value) else len(o)


def helped_hurt(d) -> tuple[float, float]:
    """The shares of papers whose difference is above 0 and below 0 (NaN without papers)."""
    x = _clean(d)
    if x.size == 0:
        return math.nan, math.nan
    return float((x > 0).mean()), float((x < 0).mean())
