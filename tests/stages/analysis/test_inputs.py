"""The inputs of the analysis (stages/analysis/inputs.py): the open answers scored again (names behind the counts,
a stored count that disagrees, a paper outside the papers file, a broken row), the compare run scored by today's
panel, the per-bin rule, the example picks and the NaN rules of the shares and means."""

import math

import pandas as pd
import pytest

from elm.stages.analysis.inputs import (MC, Inputs, SkipEntry, differs, mean, per_bin, pick, pick_each, score_compare,
                                        score_open, share)
from elm.stages.analysis.results import ALL

from .conftest import open_row, toy_papers

PAPERS = {p["paper_id"]: p for p in toy_papers()}


def test_score_open_adds_the_names_behind_the_counts():
    df, counts = score_open([open_row("p_near"), open_row("p_cut")], PAPERS)
    near = df.set_index("paper_id").loc["p_near"]
    assert near["hallucinated"] == ["J. Smith"] and near["unretrieved"] == ["A. Smith"]
    assert near["pairs"] == [("B. Jones", "B. Jones")] and near["recall_level"] == "R1"
    assert near["info"] == 0.5 and near["truth"] == 0.5 and near["n_authors"] == 2
    assert counts == {"n_rows": 2, "n_without_paper": 0, "n_rescore_mismatch": 0}


def test_score_open_counts_mismatches_and_uses_the_panel():
    """A stored row whose counts come from another scorer (m = 2, h = 0, u = 0, HR2 = 0: "R2") is counted once in
    n_rescore_mismatch, and the table carries today's panel's values (m = 1, h = 1, u = 1, HR2 = 2/3: R1), so every
    entry reads one scorer; a row of a paper outside the papers file is counted and left out."""
    stale = dict(open_row("p_near"), m=2, h=0, u=0, hr2=0.0, n_names=9, parse_class="preamble")
    df, counts = score_open([stale, {**open_row("p_near"), "paper_id": "unknown"}], PAPERS)
    assert counts == {"n_rows": 2, "n_without_paper": 1, "n_rescore_mismatch": 1}
    row = df.iloc[0]
    assert (row["m"], row["h"], row["u"], row["n_names"], row["parse_class"]) == (1, 1, 1, 2, "clean_list")
    assert row["hr2"] == pytest.approx(2 / 3) and row["recall_level"] == "R1" and row["rescore_mismatch"] == 1


def test_a_stored_hr2_of_nan_is_a_mismatch_not_a_refusal():
    """A broken stored row (names true authors, HR2 null) used to refuse the run; now the panel's HR2 replaces it
    and the row is counted (differs: a missing, NaN or other value)."""
    df, counts = score_open([dict(open_row("p_near"), hr2=float("nan"))], PAPERS)
    assert counts["n_rescore_mismatch"] == 1 and df["recall_level"].tolist() == ["R1"]
    assert differs(None, 1) and differs(float("nan"), 0) and differs("x", 1) and differs(0.5, 0.5000001)
    assert not differs(1, 1.0) and not differs(2 / 3, 0.6666666666666666)


def test_a_nan_m_is_r0():
    df, counts = score_open([dict(open_row("p_refuse"), m=float("nan"))], PAPERS)
    assert df["recall_level"].tolist() == ["R0"] and counts["n_rescore_mismatch"] == 1


def test_rows_without_a_paper_give_an_empty_table_with_columns():
    df, counts = score_open([{**open_row("p_near"), "paper_id": "unknown"}], PAPERS)
    assert df.empty and "paper_id" in df.columns and "recall_level" in df.columns
    assert counts == {"n_rows": 1, "n_without_paper": 1, "n_rescore_mismatch": 0}


def test_score_compare_uses_todays_panel():
    df = score_compare({"p_refuse": "The authors are: C. Wu; D. Park; E. Lee", "unknown": "X"}, PAPERS)
    assert df["paper_id"].tolist() == ["p_refuse"] and df["recall_level"].tolist() == ["R2"]
    assert score_compare({}, PAPERS).empty


def test_per_bin_order_and_all():
    df = pd.DataFrame({"citation_bin": ["4097+", "0-2", "0-2"], "x": [1, 2, 3]})
    t = per_bin(df, lambda s: {"total": int(s["x"].sum())})
    assert t["bin"].tolist() == ["0-2", "4097+", ALL] and t["n"].tolist() == [2, 1, 3] and t["total"].tolist() == [5, 1, 6]


def test_picks_are_spaced_and_fixed():
    assert pick(list("abcdefg"), 3) == ["a", "d", "g"] and pick([], 3) == [] and pick(list("ab"), 3) == ["a", "b"]
    assert pick_each([["r1", "r2"], [], ["c1"]], 3) == ["r1", "c1", "r2"]


def test_shares_and_means_of_nothing_are_nan():
    assert math.isnan(share(0, 0)) and share(1, 4) == 0.25
    assert math.isnan(mean([])) and mean([1, float("nan"), None, 3]) == 2.0


def test_inputs_need_and_kind():
    inp = Inputs(settings={}, papers=PAPERS, mc={"team": pd.DataFrame()})
    with pytest.raises(SkipEntry, match="kind 'team'"):
        inp.kind("team")
    inp.missing[MC] = "mc_results.jsonl is missing"
    with pytest.raises(SkipEntry, match="no multiple choice: mc_results.jsonl is missing"):
        inp.kind("team")
