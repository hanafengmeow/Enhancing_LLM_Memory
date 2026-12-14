"""The bin table of a score run from its per-paper rows (results.BIN_COLUMNS): a row for each of the dataset's 13
citation bins that holds papers, and one over all papers. Each side's mean of a measure is over the bin's papers (a
count is a mean per paper, never per 100 papers); the difference is paired per paper, method minus baseline, with a
percentile bootstrap interval that resamples author blocks (the papers of a block are drawn together:
shared_core.stats.paired.bootstrap_ci, as CAA's, BiPO's, gen-select's and starts_choice's statistics). A paper
without a value (precision of a side whose answers have no names) is left out of that mean, and out of the difference
when either side lacks it; the papers left out are counted.
"""

from __future__ import annotations

import numpy as np
from shared_core.stats.paired import bootstrap_ci

from .answers import METRICS
from .results import ALL, BIN_COLUMNS, BINS, SIDES


def _values(rows: list[dict], column: str) -> np.ndarray:
    """A column as numbers, NaN for no value."""
    return np.array([np.nan if r[column] is None else r[column] for r in rows], dtype=float)


def _mean(x: np.ndarray):
    """The mean of the values that are there; None without any."""
    x = x[~np.isnan(x)]
    return float(x.mean()) if x.size else None


def bin_row(citation_bin: str, rows: list[dict], n_boot: int, seed: int, level: float) -> dict:
    """One row of the bin table over the paper rows ``rows`` (at least one)."""
    blocks = [r["block_id"] for r in rows]
    out = {"citation_bin": citation_bin, "papers": len(rows)}
    for side in SIDES:
        out[f"{side}_answers"] = sum(r[f"{side}_answers"] for r in rows)
        out[f"{side}_answers_no_names"] = round(sum(r[f"{side}_no_names"] * r[f"{side}_answers"] for r in rows))
        out[f"{side}_papers_no_precision"] = sum(r[f"{side}_precision"] is None for r in rows)
    for x in METRICS:
        base, method = _values(rows, f"baseline_{x}"), _values(rows, f"method_{x}")
        d = method - base                                           # NaN where either side has no value
        low, high = bootstrap_ci(d, n_boot, seed, level, blocks)
        out.update({f"baseline_{x}": _mean(base), f"method_{x}": _mean(method), f"d_{x}": _mean(d),
                    f"d_{x}_low": None if np.isnan(low) else low, f"d_{x}_high": None if np.isnan(high) else high})
    out["d_precision_papers"] = int((~np.isnan(_values(rows, "method_precision") - _values(rows, "baseline_precision"))).sum())
    for k in ("gained", "lost", "method_read", "method_rule_agrees", "method_cut_before_final"):
        out[k] = sum(r[k] for r in rows)
    return {k: out[k] for k in BIN_COLUMNS}                         # in the documented order


def bin_table(rows: list[dict], n_boot: int, seed: int, level: float) -> list[dict]:
    """BIN_COLUMNS: the bins of BINS that hold papers, in the dataset's order, then ALL. A paper of an unknown bin is
    refused, never left out."""
    unknown = sorted({r["citation_bin"] for r in rows} - set(BINS))
    if unknown:
        raise ValueError(f"unknown citation bin(s) {unknown}")
    if not rows:
        raise ValueError("no papers")
    by_bin = [(b, [r for r in rows if r["citation_bin"] == b]) for b in BINS]
    return [bin_row(b, part, n_boot, seed, level) for b, part in [*by_bin, (ALL, rows)] if part]
