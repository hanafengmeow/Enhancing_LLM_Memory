"""summary.py: every paper weighs the same, a paper with no value is left out of that metric (n_papers says so), the
interval holds the mean, groups and bins are summarised, contrasts are paired per paper against greedy, and found
counts only the papers greedy missed."""

import math

import numpy as np
import pandas as pd
import pytest

from gen_select.evaluate.results import ALL_PAPERS, GREEDY
from gen_select.evaluate.scoring import METRICS
from gen_select.evaluate.summary import mean_interval, summarise


def _row(setting, way, k, pid, b, m, hr4=0.5):
    return {"setting": setting, "temperature": 0.0 if setting == GREEDY else 1.0, "sample_run": "", "way": way, "k": k,
            "paper_id": pid, "citation_bin": b, **{x: 0.0 for x in METRICS}, "m": m, "named_any": float(m > 0), "hr4": hr4}


def test_means_counts_and_found():
    rows = [_row(GREEDY, "answer", None, "p1", "0-2", 0), _row(GREEDY, "answer", None, "p2", "0-2", 1),
            _row(GREEDY, "answer", None, "p3", "3-4", 0),
            _row("T=1", "pooled", 2, "p1", "0-2", 2, math.nan), _row("T=1", "pooled", 2, "p2", "0-2", 1),
            _row("T=1", "pooled", 2, "p3", "3-4", 0)]
    s, c, f = summarise(pd.DataFrame(rows), {"cold": ["0-2", "3-4"]}, ["0-2", "3-4"], 200, 1, 0.95)
    one = s[(s.setting == "T=1") & (s.group == ALL_PAPERS)].set_index("metric")
    assert one.loc["m", "mean"] == pytest.approx(1.0) and one.loc["m", "n_papers"] == 3
    assert one.loc["hr4", "n_papers"] == 2 and one.loc["hr4", "mean"] == 0.5   # p1's NaN left out of the mean
    assert one.loc["m", "ci_low"] <= 1.0 <= one.loc["m", "ci_high"]
    assert set(s.group) == {ALL_PAPERS, "cold", "0-2", "3-4"}
    diff = c[(c.group == ALL_PAPERS) & (c.metric == "m")].iloc[0]
    assert diff["mean"] == pytest.approx((2 + 0 + 0) / 3) and diff["n_papers"] == 3      # paired: setting - greedy
    assert GREEDY not in set(c.setting)
    found = f[(f.group == ALL_PAPERS)].iloc[0]
    assert found["n_papers"] == 2 and found["share"] == pytest.approx(0.5)  # p1 and p3 missed by greedy; p1 found


def test_the_interval_of_a_constant_is_the_constant():
    n, mean, lo, hi = mean_interval(np.array([[2.0], [2.0], [2.0]]), [np.array([[0, 1, 2], [2, 2, 0]])], 0.95)
    assert (n[0], mean[0], lo[0], hi[0]) == (3, 2.0, 2.0, 2.0)
