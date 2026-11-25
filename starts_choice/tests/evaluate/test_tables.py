"""The summary tables on hand-made per-paper rows: the strata, the means and totals, the paired differences and their
author-block intervals, starts minus ordinary, the coverage and the donor null."""

import math

import numpy as np
import pytest

from shared_core.stats.paired import bootstrap_ci

from starts_choice.evaluate.results import (COVERAGE_COLUMNS, DIRECT_COLUMNS, DONOR_COLUMNS, METRICS, SUMMARY_COLUMNS)
from starts_choice.evaluate.tables import Bootstrap, coverage_table, direct_table, donor_table, strata, summary_table

BOOT = Bootstrap(200, 11, 0.95)
# paper, group, band, block, reference M, then per arm the returned M (count selector, k 8)
PAPERS = [("a", "known", "<=32", 1, 0, {"ordinary": 0, "starts": 1}), ("b", "known", "<=32", 1, 1, {"ordinary": 1, "starts": 0}),
          ("c", "known", "33-512", 2, 0, {"ordinary": 0, "starts": 2}), ("d", "recalled", ">512", 3, 2, {"ordinary": 2, "starts": 1}),
          ("e", "unknown", "<=32", 4, 0, {"ordinary": 0, "starts": 0})]


def _paper_rows(selectors=("count",)):
    rows = []
    for pid, group, band, block, ref, got in PAPERS:
        for arm, m in got.items():
            for sel in selectors:
                r = {"paper_id": pid, "group": group, "band": band, "block_id": block, "arm": arm, "k": 8, "selector": sel}
                for x in METRICS:                       # every metric follows M here: the tables treat them alike
                    r.update({f"ref_{x}": ref, x: m, f"d_{x}": m - ref})
                r.update({"recovered_ids": max(0, m - ref), "lost_ids": max(0, ref - m), "rescued": int(ref == 0 and m > 0),
                          "lost": int(ref > 0 and m == 0)})
                rows.append(r)
    return rows


def _pool_rows():
    rows = []
    for pid, group, band, block, ref, got in PAPERS:
        for arm, m in got.items():
            rows.append({"paper_id": pid, "group": group, "band": band, "block_id": block, "arm": arm, "k": 8,
                         "pool_true": m, "pool_strict": 0, "covered": int(m > 0), "covered_strict": 0,
                         "tokens": 100 if arm == "ordinary" else 120, "distinct": 3,
                         "donors": 0 if pid == "e" else 2, "donor_true": math.nan if pid == "e" else 0.5,
                         "donor_any": math.nan if pid == "e" else 0.25})
    return rows


def test_strata_are_every_group_and_all_by_every_band_and_all():
    got = [(g, b, [r["paper_id"] for r in rows]) for g, b, rows in strata([{"paper_id": p[0], "group": p[1], "band": p[2]} for p in PAPERS])]
    assert got == [("known", "all", ["a", "b", "c"]), ("known", "<=32", ["a", "b"]), ("known", "33-512", ["c"]),
                   ("recalled", "all", ["d"]), ("recalled", ">512", ["d"]), ("unknown", "all", ["e"]), ("unknown", "<=32", ["e"]),
                   ("all", "all", ["a", "b", "c", "d", "e"]), ("all", "<=32", ["a", "b", "e"]), ("all", "33-512", ["c"]), ("all", ">512", ["d"])]


def test_the_summary_by_hand():
    table = summary_table(_paper_rows(), BOOT)
    assert all(set(r) == set(SUMMARY_COLUMNS) for r in table) and len(table) == 11 * 2
    row = next(r for r in table if (r["group"], r["band"], r["arm"]) == ("known", "all", "starts"))
    assert (row["k"], row["selector"], row["papers"]) == (8, "count", 3)
    assert (row["ref_m"], row["m"], row["d_m"]) == (pytest.approx(1 / 3), 1.0, pytest.approx(2 / 3))      # (0,1,0) -> (1,0,2)
    assert (row["ref_m_total"], row["m_total"], row["recovered_ids"], row["lost_ids"], row["rescued"], row["lost"]) == (1, 3, 3, 1, 2, 1)
    lo, hi = bootstrap_ci(np.array([1.0, -1.0, 2.0]), 200, 11, 0.95, [1, 1, 2])      # papers a and b share an author block
    assert (row["d_m_low"], row["d_m_high"]) == (lo, hi) and lo <= row["d_m"] <= hi
    assert (row["d_recall"], row["d_recall_low"], row["d_jaccard_high"]) == (row["d_m"], lo, hi)
    harm = next(r for r in table if (r["group"], r["band"], r["arm"]) == ("recalled", "all", "starts"))
    assert (harm["papers"], harm["d_m"], harm["lost_ids"], harm["lost"]) == (1, -1.0, 1, 0)                # 2 -> 1: an author lost, the paper not
    assert [(r["group"], r["band"], r["arm"]) for r in table[:4]] == [("known", "all", "ordinary"), ("known", "all", "starts"),
                                                                      ("known", "<=32", "ordinary"), ("known", "<=32", "starts")]


def test_the_rows_are_ordered_by_pool_size_and_selector():
    rows = _paper_rows(("choice", "count")) + [{**r, "k": 32} for r in _paper_rows(("count",))]
    known = [(r["arm"], r["k"], r["selector"]) for r in summary_table(rows, BOOT) if (r["group"], r["band"]) == ("known", "all")]
    assert known == [("ordinary", 8, "count"), ("ordinary", 8, "choice"), ("ordinary", 32, "count"),
                     ("starts", 8, "count"), ("starts", 8, "choice"), ("starts", 32, "count")]


def test_starts_minus_ordinary_by_hand():
    table = direct_table(_paper_rows(), BOOT)
    assert all(set(r) == set(DIRECT_COLUMNS) for r in table) and len(table) == 11
    row = next(r for r in table if (r["group"], r["band"]) == ("all", "all"))
    assert (row["papers"], row["k"], row["selector"]) == (5, 8, "count")
    assert (row["ordinary_m"], row["starts_m"], row["d_m"]) == (0.6, 0.8, pytest.approx(0.2))            # (0,1,0,2,0) and (1,0,2,1,0)
    lo, hi = bootstrap_ci(np.array([1.0, -1.0, 2.0, -1.0, 0.0]), 200, 11, 0.95, [1, 1, 2, 3, 4])
    assert (row["d_m_low"], row["d_m_high"]) == (lo, hi)
    with pytest.raises(ValueError, match="do not hold the same papers"):
        direct_table([r for r in _paper_rows() if not (r["paper_id"] == "a" and r["arm"] == "ordinary")], BOOT)


def test_coverage_by_hand():
    reference = {p[0]: p[4] for p in PAPERS}
    table = coverage_table(_pool_rows(), reference, BOOT)
    assert all(set(r) == set(COVERAGE_COLUMNS) for r in table)
    o, s = (next(r for r in table if (r["group"], r["band"], r["arm"]) == ("all", "all", arm)) for arm in ("ordinary", "starts"))
    assert (o["papers"], o["covered"], o["covered_share"], o["pool_true"], o["tokens"], o["distinct"]) == (5, 2, 0.4, 3, 100.0, 3.0)
    assert (s["covered"], s["covered_share"], s["pool_true"], s["tokens"]) == (3, 0.6, 4, 120.0)
    assert (o["ref_covered"], o["ref_m_total"]) == (2, 3) == (s["ref_covered"], s["ref_m_total"])
    assert (o["d_covered"], o["d_covered_low"], o["d_covered_high"]) == (None, None, None)                # the comparator: no difference
    lo, hi = bootstrap_ci(np.array([1.0, -1.0, 1.0, 0.0, 0.0]), 200, 11, 0.95, [1, 1, 2, 3, 4])
    assert s["d_covered"] == pytest.approx(0.2) and (s["d_covered_low"], s["d_covered_high"]) == (lo, hi)


def test_the_donor_null_by_hand():
    table = donor_table(_pool_rows())
    assert all(set(r) == set(DONOR_COLUMNS) for r in table)
    row = next(r for r in table if (r["group"], r["band"], r["arm"]) == ("all", "all", "starts"))
    assert (row["papers"], row["papers_with_donors"], row["donors"], row["donor_true"], row["donor_any"]) == (5, 4, 1.6, 0.5, 0.25)
    assert (row["own_true"], row["covered_share"]) == (0.8, 0.6)
    alone = next(r for r in table if (r["group"], r["band"], r["arm"]) == ("unknown", "all", "starts"))
    assert (alone["papers_with_donors"], alone["donor_true"], alone["donor_any"]) == (0, None, None)      # no donor: empty, not 0
