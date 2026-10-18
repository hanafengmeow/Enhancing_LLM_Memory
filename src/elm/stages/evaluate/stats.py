"""The statistics of a paired comparison over papers: the mean difference, its two-sided permutation p
(random sign flips per author block, the unit of the split: the papers of one block keep their signs
together, so papers that share an author are not counted as independent; the observed statistic counts,
so p is never 0), a percentile bootstrap interval of the mean that resamples the same author blocks, the
difference between two groups of papers (known minus unknown papers, optionally matched within citation bins)
with its block bootstrap interval, the shares of papers helped and hurt, and the Spearman rank correlation
of two paired series (the proxy check). Everything is seeded and runs in numpy; the interval level comes from base.yaml evaluate.ci_level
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


def _block_index(blocks, n: int) -> np.ndarray:
    """One block id per difference as given (``None``: every paper its own block); a NaN id (a paper the split
    does not hold) becomes a block of its own."""
    b = np.arange(n) if blocks is None else np.asarray(blocks).reshape(-1)
    if b.size != n:
        raise ValueError(f"{b.size} block ids for {n} differences")
    if b.dtype.kind == "f":
        b = np.where(np.isnan(b), np.arange(n) - n - 1, b)
    return b


def block_sums(d, blocks=None) -> tuple[np.ndarray, np.ndarray]:
    """``(sum of the differences, number of differences)`` per block, NaN differences left out. Without
    ``blocks`` (or with a NaN block id) every paper is its own block, so the resampling is over papers."""
    x = np.asarray(d, dtype=float).reshape(-1)
    b = _block_index(blocks, x.size)
    keep = ~np.isnan(x)
    x, b = x[keep], b[keep]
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


# ── one group against another (known minus unknown papers) ──────────────────

def _group_totals(d, first, blocks, strata) -> tuple[np.ndarray, np.ndarray]:
    """``(sums, counts)``: arrays [block, stratum, group] (group 0 = ``first``, 1 = the others) of the
    differences' sums and counts, NaN differences left out; a NaN block id is a block of its own."""
    x = np.asarray(d, dtype=float).reshape(-1)
    g = np.asarray(first, dtype=bool).reshape(-1)
    b = _block_index(blocks, x.size)
    s = np.zeros(x.size, dtype=int) if strata is None else np.asarray(strata, dtype=object).reshape(-1)
    if g.size != x.size or s.size != x.size:
        raise ValueError(f"{g.size} group flags and {s.size} strata for {x.size} differences")
    keep = ~np.isnan(x)
    x, g, b, s = x[keep], g[keep], b[keep], s[keep]
    if x.size == 0:
        return np.zeros((0, 1, 2)), np.zeros((0, 1, 2))
    _, bi = np.unique(b, return_inverse=True)
    labels, si = np.unique(s.astype(str), return_inverse=True)
    sums, counts = np.zeros((int(bi.max()) + 1, labels.size, 2)), np.zeros((int(bi.max()) + 1, labels.size, 2))
    np.add.at(sums, (bi, si, (~g).astype(int)), x)
    np.add.at(counts, (bi, si, (~g).astype(int)), 1.0)
    return sums, counts


def _matched(sums: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(first mean, other mean)`` from totals [..., stratum, group]: each group's mean within every stratum that
    holds both groups, averaged over those strata with the first group's counts as weights (NaN without one)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        means = sums / counts
        both = (counts[..., 0] > 0) & (counts[..., 1] > 0)
        w = np.where(both, counts[..., 0], 0.0)
        total = w.sum(axis=-1)
        first = (w * np.where(both, means[..., 0], 0.0)).sum(axis=-1) / total
        other = (w * np.where(both, means[..., 1], 0.0)).sum(axis=-1) / total
    return first, other


def group_difference(d, first, n_boot: int, seed: int, level: float, blocks=None, strata=None) -> dict:
    """The mean of ``d`` (per-paper effects) over the first group's papers (``first`` true: the known papers) minus its
    mean over the others (the unknown papers), with the percentile interval at ``level`` over ``n_boot`` resamples of
    the author blocks (``blocks``: the papers of a block are drawn together, whichever group they are in; without
    blocks the papers are resampled). With ``strata`` (one label per paper: the citation bin) the comparison is
    matched: both means are taken within each stratum that holds both groups and averaged with the first group's
    counts as weights, so the unknown papers are made to look like the known papers in fame and a gain that only follows
    fame cancels; the papers of a stratum without the other group are left out. Without strata the two plain
    means are reported even when one group is missing (the difference is then NaN). Returns ``{effect_first,
    effect_other, difference, n_first, n_other, n_blocks, ci_low, ci_high}``; a resample in which a group is
    missing is left out of the interval.

    Worked example: known papers gain 0.30 in bin 4097+ and 0.10 in bin 0-2, unknown papers 0.25 and 0.05; 90 of
    the 100 known papers are in 4097+, 90 of the 100 unknown papers in 0-2. Plain: 0.28 - 0.07 = +0.21 (mostly fame);
    matched: 0.28 - 0.23 = +0.05 (the known papers' bin mix, 90 to 10, applied to the unknown papers)."""
    sums, counts = _group_totals(d, first, blocks, strata)
    total_s, total_c = sums.sum(axis=0), counts.sum(axis=0)          # [stratum, group]
    if strata is None:
        used = np.array([True])
        with np.errstate(invalid="ignore", divide="ignore"):
            f, o = total_s[0] / total_c[0]
    else:
        used = (total_c > 0).all(axis=-1)
        f, o = _matched(total_s, total_c)
    draws = []
    width = sums.shape[1] * sums.shape[2]
    flat_s, flat_c = sums.reshape(sums.shape[0], width), counts.reshape(counts.shape[0], width)
    for idx in _resamples(sums.shape[0], n_boot, seed) if sums.shape[0] else ():
        k = idx.shape[0]
        times = np.bincount((np.arange(k)[:, None] * sums.shape[0] + idx).ravel(), minlength=k * sums.shape[0])
        times = times.reshape(k, sums.shape[0]).astype(float)
        rf, ro = _matched((times @ flat_s).reshape(k, *sums.shape[1:]), (times @ flat_c).reshape(k, *counts.shape[1:]))
        draws.append(rf - ro)
    lo, hi = _interval(draws, level)
    return {"effect_first": float(f), "effect_other": float(o), "difference": float(f - o),
            "n_first": int(total_c[used, 0].sum()), "n_other": int(total_c[used, 1].sum()),
            "n_blocks": int((counts[:, used, :].sum(axis=(1, 2)) > 0).sum()), "ci_low": lo, "ci_high": hi}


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
