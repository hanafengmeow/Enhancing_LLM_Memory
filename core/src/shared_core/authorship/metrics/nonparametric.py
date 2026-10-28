"""The rank and resampling statistics several stages share, one owner each (code.md: never a copy): tie-averaged ranks
(the evaluate stage's Spearman correlation, analysis E6's Mann-Whitney AUC) and the percentile bootstrap (its draws
and its interval: the evaluate stage's block bootstrap, analysis E4's interval of a separation share). Numpy only;
the caller passes its own random generator, so each stage keeps its seeds.

    average_ranks([3, 1, 3, 2]) -> [3.5, 1, 3.5, 2]           (the two 3s share ranks 3 and 4)
    resamples(n_units, n_boot, rng)                             the draws, in chunks of at most CHUNK_CELLS indexes
    quantile_interval(values, *two_sided(0.95))                 the percentile interval of the resampled statistics
"""

from __future__ import annotations

import math

import numpy as np

CHUNK_CELLS = 2_000_000   # the memory bound of one block of draws (indexes per chunk), not a setting: the draws per
                          # chunk depend on it, so it never changes for a stage whose finished runs must rebuild


def average_ranks(x) -> np.ndarray:
    """1-based ranks of the values, tied values sharing their mean rank (vectorised: E6's shuffle nulls call it
    hundreds of thousands of times). Each NaN is its own run of ties (NaN != NaN), ranked where a stable sort puts it."""
    x = np.asarray(x)
    n = len(x)
    order = np.argsort(x, kind="stable")
    s = x[order]
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])              # the first index of every run of ties
    ends = np.r_[starts[1:], n]
    ranks = np.empty(n, dtype=float)
    ranks[order] = np.repeat((starts + ends - 1) / 2 + 1, ends - starts)
    return ranks


def resamples(n_units: int, n_boot: int, rng: np.random.Generator, chunk_cells: int = CHUNK_CELLS):
    """The bootstrap draws: arrays [k, n_units] of unit indexes drawn with replacement from ``rng``, ``n_boot`` rows in
    all, k at most ``chunk_cells // n_units`` per array (at least 1). The same generator state gives the same draws."""
    chunk = max(1, min(n_boot, int(chunk_cells // max(1, n_units))))
    done = 0
    while done < n_boot:
        k = min(chunk, n_boot - done)
        yield rng.integers(0, n_units, size=(k, n_units))
        done += k


def two_sided(level: float) -> tuple[float, float]:
    """The quantiles of a two-sided interval at ``level``: ``((1 - level) / 2, 1 - (1 - level) / 2)``."""
    return (1 - level) / 2, 1 - (1 - level) / 2


def quantile_interval(values: list[np.ndarray], q_low: float, q_high: float) -> tuple[float, float]:
    """The interval between the ``q_low`` and ``q_high`` quantiles (linear interpolation) of the resampled values, NaN
    left out; NaN, NaN without any."""
    x = np.concatenate(values) if values else np.empty(0)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return math.nan, math.nan
    lo, hi = np.quantile(x, [q_low, q_high])
    return float(lo), float(hi)
