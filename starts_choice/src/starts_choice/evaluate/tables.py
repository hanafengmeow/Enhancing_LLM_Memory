"""The evaluate step's summary tables, computed from its per-paper rows (endpoints.paper_row): a row per stratum (a
part of the split or all, crossed with a group or all, crossed with a citation band or all in summary.csv, with each of
the dataset's 13 citation bins in bins.csv); every difference is paired over the papers of the row with a percentile
bootstrap interval that resamples author blocks (shared_core.stats.paired.bootstrap_ci, as CAA's and BiPO's test
statistics and gen-select's).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from shared_core.stats.paired import bootstrap_ci

from .results import ALL, ANSWERS, BANDS, BINS, GROUPS, METRICS, PARTS


@dataclass(frozen=True)
class Bootstrap:
    """The interval's settings: resamples, seed, level (the experiment file's)."""
    n: int
    seed: int
    level: float

    def interval(self, d, blocks) -> tuple[float, float]:
        return bootstrap_ci(np.asarray(d, dtype=float), self.n, self.seed, self.level, blocks)


def strata(rows: list[dict], key: str, values: tuple) -> list[tuple[str, str, str, list[dict]]]:
    """``(part, group, value, the rows of that stratum)`` for all and every part of PARTS, crossed with every group of
    GROUPS and all, crossed with ``values`` of the rows' column ``key`` (ALL among them takes every row), in that
    order; a stratum without rows is left out."""
    out = []
    for p in (ALL, *PARTS):
        in_part = rows if p == ALL else [r for r in rows if r["part"] == p]
        for g in (*GROUPS, ALL):
            in_group = in_part if g == ALL else [r for r in in_part if r["group"] == g]
            for v in values:
                part = in_group if v == ALL else [r for r in in_group if r[key] == v]
                if part:
                    out.append((p, g, v, part))
    return out


def _mean(values) -> float:
    return float(np.mean(list(values)))


def _stats(r: list[dict], boot: Bootstrap) -> dict:
    """results._STATS of the papers ``r`` of one stratum."""
    blocks = [x["block_id"] for x in r]
    row = {"papers": len(r), **{f"{a}_{m}": _mean(x[f"{a}_{m}"] for x in r) for a in ANSWERS for m in METRICS}}
    for col in ("d", "d_once"):
        for m in METRICS:
            lo, hi = boot.interval([x[f"{col}_{m}"] for x in r], blocks)
            row.update({f"{col}_{m}": _mean(x[f"{col}_{m}"] for x in r), f"{col}_{m}_low": lo, f"{col}_{m}_high": hi})
    row.update({"greedy_m_total": sum(x["greedy_m"] for x in r), "method_m_total": sum(x["method_m"] for x in r),
                "greedy_any": sum(x["greedy_m"] > 0 for x in r), "method_any": sum(x["orders_with_true"] > 0 for x in r)})
    return row


def summary_table(paper_rows: list[dict], boot: Bootstrap) -> list[dict]:
    """SUMMARY_COLUMNS: per part, group and citation band (all, then the three bands)."""
    return [{"part": p, "group": g, "band": b, **_stats(r, boot)} for p, g, b, r in strata(paper_rows, "band", (ALL, *BANDS))]


def bin_table(paper_rows: list[dict], boot: Bootstrap) -> list[dict]:
    """BIN_COLUMNS: per part, group and citation bin, the dataset's 13 in order."""
    return [{"part": p, "group": g, "citation_bin": b, **_stats(r, boot)} for p, g, b, r in strata(paper_rows, "citation_bin", BINS)]
