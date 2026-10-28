"""The shared rank and resampling statistics (shared_core.authorship.metrics.nonparametric): tie-averaged ranks (the
evaluate stage's Spearman, analysis E6's AUC), the bootstrap draws in chunks, the two-sided quantiles and the
percentile interval (the evaluate stage's block bootstrap, analysis E4)."""

import math

import numpy as np
import pytest

from shared_core.authorship.metrics import nonparametric as npm  # noqa: E402


def _loop_ranks(v: np.ndarray) -> np.ndarray:
    """The evaluate stage's former loop (stats.average_ranks before 2026-10-21): the reference the vectorised one
    must equal, ties included."""
    order = np.argsort(v, kind="mergesort")
    s, ranks, i = v[order], np.empty(v.size), 0
    while i < v.size:
        j = i
        while j + 1 < v.size and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def test_average_ranks_share_the_mean_rank_of_a_tie():
    assert npm.average_ranks(np.array([3.0, 1.0, 3.0, 2.0])).tolist() == [3.5, 1.0, 3.5, 2.0]
    assert npm.average_ranks(np.array([1.0, 2.0, 2.0, 5.0])).tolist() == [1.0, 2.5, 2.5, 4.0]
    assert npm.average_ranks(np.array([2.0, 2.0, 2.0])).tolist() == [2.0, 2.0, 2.0]        # all tied
    assert npm.average_ranks(np.array([5.0])).tolist() == [1.0] and npm.average_ranks(np.array([])).tolist() == []
    assert npm.average_ranks([0.0, -0.0, 1.0]).tolist() == [1.5, 1.5, 3.0]                 # -0.0 ties with 0.0
    x = np.random.default_rng(1).integers(0, 5, 200).astype(float)        # many ties: the same as a plain rank average
    expected = np.array([np.mean(np.flatnonzero(np.sort(x) == v)) + 1 for v in x])
    assert np.allclose(npm.average_ranks(x), expected)


def test_average_ranks_equal_the_former_loop_bit_for_bit():
    rng = np.random.default_rng(0)
    for n in (0, 1, 2, 7, 50, 333):
        for k in (1, 3, 10):
            v = rng.integers(-k, k, n).astype(float)
            assert npm.average_ranks(v).tobytes() == _loop_ranks(v).tobytes()
        v = rng.random(n)
        assert npm.average_ranks(v).tobytes() == _loop_ranks(v).tobytes()


def test_resamples_come_in_chunks_and_follow_the_generator():
    chunks = list(npm.resamples(10, 25, np.random.default_rng(3), chunk_cells=100))     # at most 10 rows of 10 indexes
    assert [c.shape for c in chunks] == [(10, 10), (10, 10), (5, 10)]
    assert all(c.min() >= 0 and c.max() < 10 for c in chunks)
    again = list(npm.resamples(10, 25, np.random.default_rng(3), chunk_cells=100))
    assert all((a == b).all() for a, b in zip(chunks, again))                        # the same seed: the same draws
    one = list(npm.resamples(10, 25, np.random.default_rng(3), chunk_cells=250))
    assert len(one) == 1 and (one[0] == np.random.default_rng(3).integers(0, 10, size=(25, 10))).all()   # one call
    assert [c.shape for c in npm.resamples(5_000_000, 2, np.random.default_rng(0))] == [(1, 5_000_000), (1, 5_000_000)]


def test_quantile_interval_and_two_sided():
    assert npm.two_sided(0.9) == pytest.approx((0.05, 0.95))
    assert npm.quantile_interval([np.arange(101.0)], 0.1, 0.9) == (10.0, 90.0)
    assert npm.quantile_interval([np.array([1.0, math.nan]), np.array([3.0])], 0.0, 1.0) == (1.0, 3.0)   # NaN left out
    assert all(math.isnan(x) for x in npm.quantile_interval([], 0.025, 0.975))
    assert all(math.isnan(x) for x in npm.quantile_interval([np.array([math.nan])], 0.025, 0.975))
    x = np.random.default_rng(2).random(999)
    assert npm.quantile_interval([x], 0.025, 0.975) == (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))
