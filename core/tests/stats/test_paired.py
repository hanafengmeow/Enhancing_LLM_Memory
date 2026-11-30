"""The paired statistics (shared_core.stats.paired, copied from elm.stages.evaluate.stats): shuffled labels give a uniform p, a known effect is
found, the bootstrap interval covers it, ranks and helped / hurt shares, the Spearman correlation."""

import math

import numpy as np
import pytest

from shared_core.authorship.metrics.nonparametric import average_ranks  # noqa: E402
from shared_core.common.config import load_config  # noqa: E402
from shared_core.stats import paired as stats  # noqa: E402

LEVEL = load_config()["evaluate"]["ci_level"]          # 0.95: the level every interval of the stage uses (base.yaml)


def test_shuffled_labels_give_a_uniform_p():
    rng = np.random.default_rng(0)
    ps = np.array([stats.paired_permutation(rng.normal(0, 1, 30), 300, seed)[1] for seed in range(300)])
    assert 0.02 <= (ps < 0.05).mean() <= 0.09 and 0.4 <= ps.mean() <= 0.6
    assert 0.15 <= (ps < 0.25).mean() <= 0.35


def test_signs_flip_per_author_block():
    """Plan v3 section 8 (audit STE-F6, user 2026-10-14). Worked example: 30 papers of one author block (a
    common name, say "wang_y|biology") each gain 1 under the push, 10 papers of their own blocks gain 0. Per
    paper the gain looks certain (p at its floor, 1 / (n + 1)); per block it is one unit of evidence, and
    every flip of it gives the same |mean| of 0.75, so p = 1."""
    d = np.array([1.0] * 30 + [0.0] * 10)
    blocks = [7] * 30 + list(range(100, 110))
    stat, p_paper = stats.paired_permutation(d, 999, seed=0)
    stat_b, p_block = stats.paired_permutation(d, 999, seed=0, blocks=blocks)
    assert stat == stat_b == pytest.approx(0.75)
    assert p_paper == pytest.approx(1 / 1000) and p_block == 1.0
    assert stats.paired_permutation(d, 999, seed=0, blocks=list(range(40))) == (stat, p_paper)   # one paper per block = per paper
    # the same gain spread over 10 blocks of 3 papers: now 10 units of evidence, p near 2 / 2^10
    _, p_ten = stats.paired_permutation(d, 9999, seed=1, blocks=np.repeat(np.arange(10), 3).tolist() + list(range(100, 110)))
    assert 0.0005 < p_ten < 0.006
    # a NaN block id (a paper the split does not hold) is a block of its own; a NaN difference is left out
    assert stats.paired_permutation([1.0, 1.0, math.nan], 99, 0, blocks=[3.0, math.nan, 3.0])[0] == 1.0
    with pytest.raises(ValueError, match="block ids"):
        stats.paired_permutation([1.0, 2.0], 10, 0, blocks=[0])


def test_block_flips_give_a_uniform_p_under_the_null():
    rng = np.random.default_rng(5)
    ps = np.array([stats.paired_permutation(rng.normal(0, 1, 40), 300, seed, blocks=rng.integers(0, 12, 40))[1] for seed in range(300)])
    assert 0.02 <= (ps < 0.05).mean() <= 0.09 and 0.4 <= ps.mean() <= 0.6


def test_a_known_effect_is_found_and_bounded():
    rng = np.random.default_rng(1)
    d = rng.normal(0.8, 1.0, 40)
    stat, p = stats.paired_permutation(d, 2000, seed=3)
    assert stat == pytest.approx(d.mean()) and p < 0.01 and p >= 1 / 2001
    lo, hi = stats.bootstrap_ci(d, 500, 3, LEVEL)
    assert lo < d.mean() < hi and 0.3 < lo and hi < 1.4
    assert stats.paired_permutation(d, 2000, seed=3) == stats.paired_permutation(d, 2000, seed=3)      # seeded


def test_bootstrap_resamples_author_blocks_not_papers():
    """Papers of one block move together: with every paper in one block the interval collapses to the
    mean; with two blocks of opposite means it is wide; per-paper resampling (no blocks) is the old answer."""
    d = np.array([1.0] * 30 + [-1.0] * 30)
    two = [0] * 30 + [1] * 30
    sums, counts = stats.block_sums(d, two)
    assert sums.tolist() == [30.0, -30.0] and counts.tolist() == [30.0, 30.0]
    assert stats.block_sums([1.0, math.nan, 2.0], [5, 5, 7])[0].tolist() == [1.0, 2.0]       # NaN left out; ids need not be 0..n
    assert stats.block_sums([1.0, 2.0, 3.0], [1.0, math.nan, math.nan])[1].tolist() == [1.0, 1.0, 1.0]   # a missing id: its own block
    assert stats.bootstrap_ci(d, 200, 0, LEVEL, blocks=[0] * 60) == (0.0, 0.0)                # one block: nothing to resample
    lo, hi = stats.bootstrap_ci(d, 200, 0, LEVEL, blocks=two)
    assert lo == -1.0 and hi == 1.0                                                          # only the three block mixes exist
    lo_p, hi_p = stats.bootstrap_ci(d, 200, 0, LEVEL)
    assert -0.5 < lo_p < 0 < hi_p < 0.5                                                      # papers resampled: far narrower
    assert stats.bootstrap_ci(d, 200, 0, LEVEL, blocks=list(range(60))) == (lo_p, hi_p)        # one paper per block = per paper
    rng = np.random.default_rng(2)
    x = rng.normal(0.5, 1.0, 60)
    blocks = np.repeat(np.arange(6), 10)
    lo_b, hi_b = stats.bootstrap_ci(x, 500, 1, LEVEL, blocks=blocks)
    assert lo_b < x.mean() < hi_b
    with pytest.raises(ValueError, match="block ids"):
        stats.bootstrap_ci(d, 10, 0, LEVEL, blocks=[0, 1])


def test_edge_cases_rank_and_shares():
    assert all(math.isnan(x) for x in stats.paired_permutation([math.nan, math.nan], 10, 0))
    assert stats.paired_permutation([0.0, 0.0, 0.0], 10, 0) == (0.0, 1.0)
    assert all(math.isnan(x) for x in stats.bootstrap_ci([], 10, 0, LEVEL))
    assert stats.helped_hurt([1.0, -1.0, 0.0, 2.0, math.nan], 1) == (0.5, 0.25)
    assert all(math.isnan(x) for x in stats.helped_hurt([], 1))


def test_spearman_ranks_with_ties_and_nans():
    assert stats.average_ranks is average_ranks                                                   # the one owner
    assert stats.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)                  # a perfect proxy
    assert stats.spearman([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)                 # a reversed one
    assert stats.spearman([1, 2, 3, 4], [1, 100, 2, 1000]) == pytest.approx(0.8)                 # ranks, not values
    assert stats.spearman([1, 2, 3, 4, 5], [1, 2, 3, math.nan, 5]) == pytest.approx(1.0)         # the NaN pair left out
    assert math.isnan(stats.spearman([1, 2, 3], [2, 2, 2])) and math.isnan(stats.spearman([1], [2]))
    assert math.isnan(stats.spearman([], []))
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    assert abs(stats.spearman(x, rng.normal(size=200))) < 0.2 and stats.spearman(x, x ** 3) == pytest.approx(1.0)


def test_known_minus_unknown_overall_and_matched_within_bins():
    """Plan v3 section 8 (audit STE-F5): the gain on the known papers must exceed the gain on the unknown ones.
    Worked example: known papers gain 0.30 in bin 4097+ and 0.10 in bin 0-2, unknown papers 0.25 and 0.05; 90 of the
    100 known papers are in 4097+, 90 of the 100 unknown papers in 0-2. Over all papers the difference is 0.28 - 0.07 = +0.21, mostly fame; matched within bins
    (the unknown papers weighted to the known papers' 90:10 mix) it is 0.28 - 0.23 = +0.05, the same in every resample."""
    d = np.array([0.30] * 90 + [0.10] * 10 + [0.25] * 10 + [0.05] * 90)
    first = np.array([True] * 100 + [False] * 100)
    bins = np.array(["4097+"] * 90 + ["0-2"] * 10 + ["4097+"] * 10 + ["0-2"] * 90, dtype=object)
    plain = stats.group_difference(d, first, 500, 1, LEVEL)
    assert plain["difference"] == pytest.approx(0.21) and plain["effect_first"] == pytest.approx(0.28) and plain["effect_other"] == pytest.approx(0.07)
    assert plain["n_first"] == plain["n_other"] == 100 and plain["n_blocks"] == 200 and plain["ci_low"] < 0.21 < plain["ci_high"]
    matched = stats.group_difference(d, first, 500, 1, LEVEL, strata=bins)
    assert matched["difference"] == pytest.approx(0.05) and matched["effect_other"] == pytest.approx(0.23)
    assert matched["ci_low"] == pytest.approx(0.05) and matched["ci_high"] == pytest.approx(0.05)
    # the 90 high-bin known papers in one author block: they are drawn together, so the interval is far wider
    one = stats.group_difference(d, first, 500, 1, LEVEL, blocks=[0] * 90 + list(range(1, 111)))
    assert one["n_blocks"] == 111 and (one["ci_high"] - one["ci_low"]) > 4 * (plain["ci_high"] - plain["ci_low"])
    # a stratum without unknown papers is left out of the matched difference; without any at all it is NaN
    part = stats.group_difference(d[:110], first[:110], 100, 1, LEVEL, strata=bins[:110])
    assert part["n_first"] == 90 and part["n_other"] == 10 and part["difference"] == pytest.approx(0.05)
    alone = stats.group_difference(d[:100], first[:100], 100, 1, LEVEL)
    assert alone["effect_first"] == pytest.approx(0.28) and math.isnan(alone["difference"]) and alone["n_other"] == 0
    assert math.isnan(alone["ci_low"]) and math.isnan(stats.group_difference([], [], 10, 1, LEVEL, strata=[])["difference"])
    with pytest.raises(ValueError, match="group flags"):
        stats.group_difference([1.0, 2.0], [True], 10, 1, LEVEL)


def test_helped_and_hurt_follow_the_metric_direction():
    """Gemini audit AC-1 (2026-11-30, as src/elm's 7ea45a4): a fall of HR2, H or U helps; n_names is only counted,
    neither helped nor hurt."""
    from shared_core.authorship.metrics.panel import better_sign
    d = [-0.1, -0.2, 0.1, 0.0]
    assert stats.helped_hurt(d, better_sign("hr2")) == (0.5, 0.25)
    assert stats.helped_hurt(d, better_sign("m")) == (0.25, 0.5)
    assert all(math.isnan(x) for x in stats.helped_hurt([1.0, -1.0], better_sign("n_names")))
    with pytest.raises(ValueError, match="sign"):
        stats.helped_hurt([1.0], 2)

