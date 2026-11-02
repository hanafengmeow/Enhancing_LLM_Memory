"""The paper-level values of an evaluate run averaged over papers, with percentile bootstrap intervals.

- Every paper weighs the same within a group, as in the prior work's per-bin means; a paper with no value for a metric
  (HR4 of a list with no name) is left out of that metric's mean, and n_papers says how many count.
- The unit resampled is the paper: a paper's answers share its title and its true authors, so its answers are not
  independent draws; its paper-level value (from all its answers, estimators.py) is the one number it contributes.
- Within a group every setting, way, k and metric is resampled with the same draws (seeded by the run's seed and the
  group's position), so two settings' intervals come from the same resampled papers.
- contrasts: each sampled setting minus greedy, paper by paper (the same papers, paired), with the interval from the
  same draws: two separate intervals that overlap say nothing about the difference; the paired one does. Intervals are
  pointwise (one per row), not joint over the many bins, k and temperatures.
- found: among the papers whose greedy answer named no true author, the mean chance that k sampled answers name one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from shared_core.authorship.metrics.nonparametric import quantile_interval, resamples, two_sided

from .estimators import POOLED
from .results import ALL_PAPERS, CONTRAST_COLUMNS, FOUND_COLUMNS, GREEDY, SUMMARY_COLUMNS
from .scoring import METRICS

KEYS = ["setting", "temperature", "way", "k"]


def paper_groups(bins: pd.Series, groups: dict[str, list[str]], bin_order: list[str]) -> list[tuple[str, np.ndarray]]:
    """``[(group, boolean mask over the papers)]``: all papers, each group of bins, then each bin in ``bin_order``."""
    out = [(ALL_PAPERS, np.ones(len(bins), dtype=bool))]
    out += [(g, bins.isin(b).to_numpy()) for g, b in groups.items()]
    return out + [(b, (bins == b).to_numpy()) for b in bin_order]


def mean_interval(values: np.ndarray, draws: list[np.ndarray], level: float) -> tuple[int, float, float, float]:
    """``(n with a value, mean, low, high)`` of the columns of ``values`` [papers, metrics] -> each a vector over
    metrics: the NaN-free mean and the percentile interval of the resampled NaN-free means."""
    ok = ~np.isnan(values)
    n = ok.sum(axis=0)
    mean = np.where(n > 0, np.nansum(values, axis=0) / np.maximum(n, 1), np.nan)
    boot = []
    for idx in draws:
        v, o = values[idx], ok[idx]                                         # [draws, papers, metrics]
        c = o.sum(axis=1)
        boot.append(np.where(c > 0, np.where(o, v, 0).sum(axis=1) / np.maximum(c, 1), np.nan))
    boot = np.concatenate(boot)                                             # [n_boot, metrics]
    q = two_sided(level)
    lo, hi = zip(*(quantile_interval([boot[:, j]], *q) for j in range(values.shape[1])))
    return n, mean, np.array(lo), np.array(hi)


def summarise(values: pd.DataFrame, groups: dict[str, list[str]], bin_order: list[str], n_boot: int, seed: int,
              level: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(summary, contrasts, found) tables (results.SUMMARY_COLUMNS, CONTRAST_COLUMNS, FOUND_COLUMNS) from the paper
    values (results.PAPER_COLUMNS)."""
    papers = values.drop_duplicates("paper_id").set_index("paper_id")["citation_bin"].sort_index()
    greedy = values[values["setting"] == GREEDY].set_index("paper_id").reindex(papers.index)
    no_greedy_hit = (greedy["m"] == 0).to_numpy()
    greedy_values = greedy[list(METRICS)].to_numpy(float)
    rows, contrasts, found = [], [], []
    for gi, (group, mask) in enumerate(paper_groups(papers, groups, bin_order)):
        draws = list(resamples(int(mask.sum()), n_boot, np.random.default_rng([seed, gi])))
        hit_mask = mask & no_greedy_hit
        hit_draws = list(resamples(int(hit_mask.sum()), n_boot, np.random.default_rng([seed, gi, 1])))
        for key, part in values.groupby(KEYS, dropna=False, sort=False):
            part = part.set_index("paper_id").reindex(papers.index)
            n, mean, lo, hi = mean_interval(part[list(METRICS)].to_numpy(float)[mask], draws, level)
            for j, metric in enumerate(METRICS):
                rows.append([*key, group, metric, int(n[j]), mean[j], lo[j], hi[j]])
            if key[0] != GREEDY:
                n, mean, lo, hi = mean_interval(part[list(METRICS)].to_numpy(float)[mask] - greedy_values[mask], draws, level)
                for j, metric in enumerate(METRICS):
                    contrasts.append([*key, group, metric, int(n[j]), mean[j], lo[j], hi[j]])
            if key[2] == POOLED and hit_mask.any():
                v = part[["named_any"]].to_numpy(float)[hit_mask]
                n, mean, lo, hi = mean_interval(v, hit_draws, level)
                found.append([key[0], key[1], key[3], group, int(n[0]), mean[0], lo[0], hi[0]])
    return (pd.DataFrame(rows, columns=list(SUMMARY_COLUMNS)), pd.DataFrame(contrasts, columns=list(CONTRAST_COLUMNS)),
            pd.DataFrame(found, columns=list(FOUND_COLUMNS)))
