"""The evaluate step's summary tables from per-paper rows: the strata, the means and paired differences by hand, the
interval over author blocks, and the 13 citation bins."""

import numpy as np
import pytest

from shared_core.stats.paired import bootstrap_ci

from starts_choice.evaluate.results import ALL, ANSWERS, BIN_COLUMNS, BINS, METRICS, SUMMARY_COLUMNS
from starts_choice.evaluate.tables import Bootstrap, bin_table, strata, summary_table

BOOT = Bootstrap(n=200, seed=3, level=0.95)


def _row(pid, part, group, citation_bin, band, block, greedy_m, method_m, true_share=1.0):
    r = {"paper_id": pid, "part": part, "group": group, "citation_bin": citation_bin, "band": band, "block_id": block,
         "true_share": true_share}
    for a in ANSWERS:
        for x in METRICS:
            r[f"{a}_{x}"] = 0.0
    r.update({"greedy_m": greedy_m, "once_m": greedy_m, "method_m": method_m, "probable_m": method_m})
    for x in METRICS:
        r[f"d_{x}"] = r[f"method_{x}"] - r[f"greedy_{x}"]
        r[f"d_once_{x}"] = r[f"method_{x}"] - r[f"once_{x}"]
    return r


ROWS = [_row("a", "test", "known", "0-2", "<=32", 1, 0, 1.0), _row("b", "test", "known", "0-2", "<=32", 1, 1, 0.5, true_share=0.25),
        _row("c", "test", "unknown", "33-64", "33-512", 2, 0, 0.0, true_share=0.0), _row("d", "tune", "known", "4097+", ">512", 3, 2, 2.5)]


def test_strata_are_every_part_group_and_value_with_all():
    got = [(p, g, b, len(r)) for p, g, b, r in strata(ROWS, "band", (ALL, "<=32", "33-512", ">512"))]
    assert got[0] == ("all", "known", "all", 3) and ("all", "all", "all", 4) in got and ("test", "all", "all", 3) in got
    assert ("tune", "known", ">512", 1) in got and ("test", "unknown", "33-512", 1) in got
    assert not [x for x in got if x[0] == "build"] and not [x for x in got if x[3] == 0]        # empty strata are left out
    assert [p for p, *_ in got] == sorted((p for p, *_ in got), key=["all", "build", "tune", "test"].index)


def test_the_summary_by_hand():
    """All papers: greedy names 0, 1, 0, 2 true authors (mean 0.75), the method 1, 0.5, 0, 2.5 (mean 1.0); the paired
    difference is +0.25 a paper. 2 papers have a greedy answer naming a true author; the method's side is the mean over
    the orders too (code review P2-2): the papers' shares of orders naming one, 1 + 0.25 + 0 + 1 = 2.25, not the 3
    papers with some order naming one. The interval resamples the author blocks: papers a and b are one block."""
    table = summary_table(ROWS, BOOT)
    assert all(list(r) == list(SUMMARY_COLUMNS) for r in table)
    row = next(r for r in table if (r["part"], r["group"], r["band"]) == ("all", "all", "all"))
    assert (row["papers"], row["greedy_m"], row["method_m"], row["d_m"], row["d_once_m"]) == (4, 0.75, 1.0, 0.25, 0.25)
    assert (row["greedy_m_total"], row["method_m_total"], row["greedy_any"], row["method_any"]) == (3, 4.0, 2, 2.25)
    low, high = bootstrap_ci(np.array([1.0, -0.5, 0.0, 0.5]), 200, 3, 0.95, [1, 1, 2, 3])
    assert (row["d_m_low"], row["d_m_high"]) == (low, high) and low <= 0.25 <= high
    test_known = next(r for r in table if (r["part"], r["group"], r["band"]) == ("test", "known", "<=32"))
    assert (test_known["papers"], test_known["d_m"]) == (2, 0.25)
    one_block = bootstrap_ci(np.array([1.0, -0.5]), 200, 3, 0.95, [1, 1])
    assert (test_known["d_m_low"], test_known["d_m_high"]) == one_block == (0.25, 0.25)        # one block: nothing to resample


def test_the_bins_table_has_a_row_per_citation_bin_in_the_dataset_s_order():
    table = bin_table(ROWS, BOOT)
    assert all(list(r) == list(BIN_COLUMNS) for r in table)
    allrows = [r for r in table if (r["part"], r["group"]) == ("all", "all")]
    assert [r["citation_bin"] for r in allrows] == ["0-2", "33-64", "4097+"] and [r["papers"] for r in allrows] == [2, 1, 1]
    assert [r["d_m"] for r in allrows] == [0.25, 0.0, 0.5]
    assert len(BINS) == 13 and BINS[0] == "0-2" and BINS[-1] == "4097+" and "all" not in {r["citation_bin"] for r in table}
    with pytest.raises(KeyError):
        summary_table([{k: v for k, v in ROWS[0].items() if k != "block_id"}], BOOT)
