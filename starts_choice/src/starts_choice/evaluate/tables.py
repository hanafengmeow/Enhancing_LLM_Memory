"""The evaluate step's summary tables, computed from its per-paper rows (endpoints.paper_rows, endpoints.pool_row):
every table has one row per stratum (a group of the split or all, crossed with a citation band or all) and pool, and
every difference is paired over the papers of the row with a percentile bootstrap interval that resamples author
blocks (shared_core.stats.paired.bootstrap_ci, as CAA's and BiPO's test statistics). The logic of
experimental/scripts/routes/read.py (summarize_group, direct_table), with the group strata, recall and jaccard added.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from shared_core.stats.paired import bootstrap_ci

from ..answer.results import ARMS, ORDINARY, STARTS
from .results import ALL, BANDS, GROUPS, METRICS, SELECTORS


@dataclass(frozen=True)
class Bootstrap:
    """The interval's settings: resamples, seed, level (base.yaml evaluate; the seed is the answer runs')."""
    n: int
    seed: int
    level: float

    def interval(self, d, blocks) -> tuple[float, float]:
        return bootstrap_ci(np.asarray(d, dtype=float), self.n, self.seed, self.level, blocks)


def strata(rows: list[dict]) -> list[tuple[str, str, list[dict]]]:
    """``(group, band, the rows of that stratum)`` for every group of GROUPS and all, crossed with all and every band
    of BANDS, in that order; a stratum without rows is left out."""
    out = []
    for g in (*GROUPS, ALL):
        in_group = rows if g == ALL else [r for r in rows if r["group"] == g]
        for b in (ALL, *BANDS):
            part = in_group if b == ALL else [r for r in in_group if r["band"] == b]
            if part:
                out.append((g, b, part))
    return out


def _mean(values) -> float:
    return float(np.mean(list(values)))


def _by(rows: list[dict], *keys: str) -> dict:
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return out


def _pools(by: dict) -> list[tuple]:
    """The pools (arm, k) or settings (arm, k, selector) present, in the order arm (ARMS), k, selector (SELECTORS)."""
    return sorted(by, key=lambda key: (ARMS.index(key[0]), key[1], *(SELECTORS.index(s) for s in key[2:])))


def summary_table(paper_rows: list[dict], boot: Bootstrap) -> list[dict]:
    """SUMMARY_COLUMNS: per stratum, pool and selector the reference's and the returned answer's mean of every metric,
    their paired difference with its interval, the totals of true authors named and of identities recovered and lost,
    and the papers rescued and lost."""
    out = []
    for group, band, part in strata(paper_rows):
        by = _by(part, "arm", "k", "selector")
        for arm, k, sel in _pools(by):
            r = by[(arm, k, sel)]
            blocks = [x["block_id"] for x in r]
            row = {"group": group, "band": band, "arm": arm, "k": k, "selector": sel, "papers": len(r)}
            for m in METRICS:
                lo, hi = boot.interval([x[f"d_{m}"] for x in r], blocks)
                row.update({f"ref_{m}": _mean(x[f"ref_{m}"] for x in r), m: _mean(x[m] for x in r),
                            f"d_{m}": _mean(x[f"d_{m}"] for x in r), f"d_{m}_low": lo, f"d_{m}_high": hi})
            row.update({"ref_m_total": sum(x["ref_m"] for x in r), "m_total": sum(x["m"] for x in r),
                        "recovered_ids": sum(x["recovered_ids"] for x in r), "lost_ids": sum(x["lost_ids"] for x in r),
                        "rescued": sum(x["rescued"] for x in r), "lost": sum(x["lost"] for x in r)})
            out.append(row)
    return out


def direct_table(paper_rows: list[dict], boot: Bootstrap) -> list[dict]:
    """DIRECT_COLUMNS: starts minus ordinary on the returned answer at the same pool size and selector, paired on the
    papers (every paper has both pools; one without its partner is refused)."""
    out = []
    for group, band, part in strata(paper_rows):
        by = _by(part, "arm", "k", "selector")
        for arm, k, sel in _pools(by):
            if arm != STARTS:
                continue
            s = {x["paper_id"]: x for x in by[(STARTS, k, sel)]}
            o = {x["paper_id"]: x for x in by.get((ORDINARY, k, sel), [])}
            if set(s) != set(o):
                raise ValueError(f"starts@{k} and ordinary@{k} ({sel}) do not hold the same papers")
            ids = list(s)
            blocks = [s[i]["block_id"] for i in ids]
            row = {"group": group, "band": band, "k": k, "selector": sel, "papers": len(ids)}
            for m in METRICS:
                d = [s[i][m] - o[i][m] for i in ids]
                lo, hi = boot.interval(d, blocks)
                row.update({f"ordinary_{m}": _mean(o[i][m] for i in ids), f"starts_{m}": _mean(s[i][m] for i in ids),
                            f"d_{m}": _mean(d), f"d_{m}_low": lo, f"d_{m}_high": hi})
            out.append(row)
    return out


def coverage_table(pool_rows: list[dict], reference: dict[str, int], boot: Bootstrap) -> list[dict]:
    """COVERAGE_COLUMNS: per stratum and pool the questions with a true author somewhere in the pool, the true
    identities in the pools, the tokens and distinct answers per question; beside them the stored greedy answer's
    (``reference``: {paper: its M}); on the starts rows the covered share minus the ordinary pool's of the same size,
    paired, with its interval."""
    out = []
    for group, band, part in strata(pool_rows):
        by = _by(part, "arm", "k")
        for arm, k in _pools(by):
            r = by[(arm, k)]
            row = {"group": group, "band": band, "arm": arm, "k": k, "papers": len(r),
                   "covered": sum(x["covered"] for x in r), "covered_share": _mean(x["covered"] for x in r),
                   "covered_strict": sum(x["covered_strict"] for x in r), "pool_true": sum(x["pool_true"] for x in r),
                   "pool_strict": sum(x["pool_strict"] for x in r), "tokens": _mean(x["tokens"] for x in r),
                   "distinct": _mean(x["distinct"] for x in r),
                   "ref_covered": sum(reference[x["paper_id"]] > 0 for x in r),
                   "ref_m_total": sum(reference[x["paper_id"]] for x in r),
                   "d_covered": None, "d_covered_low": None, "d_covered_high": None}
            if arm == STARTS:
                o = {x["paper_id"]: x for x in by.get((ORDINARY, k), [])}
                if {x["paper_id"] for x in r} != set(o):
                    raise ValueError(f"starts@{k} and ordinary@{k} do not hold the same papers")
                d = [x["covered"] - o[x["paper_id"]]["covered"] for x in r]
                lo, hi = boot.interval(d, [x["block_id"] for x in r])
                row.update({"d_covered": _mean(d), "d_covered_low": lo, "d_covered_high": hi})
            out.append(row)
    return out


def donor_table(pool_rows: list[dict]) -> list[dict]:
    """DONOR_COLUMNS: per stratum and pool the donor null (other papers' true authors the pool names) beside the
    papers' own true authors it names."""
    out = []
    for group, band, part in strata(pool_rows):
        by = _by(part, "arm", "k")
        for arm, k in _pools(by):
            r = by[(arm, k)]
            with_donors = [x for x in r if x["donors"]]
            out.append({"group": group, "band": band, "arm": arm, "k": k, "papers": len(r),
                        "papers_with_donors": len(with_donors), "donors": _mean(x["donors"] for x in r),
                        "donor_true": _mean(x["donor_true"] for x in with_donors) if with_donors else None,
                        "donor_any": _mean(x["donor_any"] for x in with_donors) if with_donors else None,
                        "own_true": _mean(x["pool_true"] for x in r), "covered_share": _mean(x["covered"] for x in r)})
    return out
