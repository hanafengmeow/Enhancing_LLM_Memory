"""The read of a reverse_score run on hand-made scores: the differences, the title-specific part, the groups."""

import pytest

from experimental.reverse_score.examples import build_examples, check_scored, control_report
from experimental.reverse_score.reading import cross, groups_of, paper_table, summarize
from shared_core.common.runs import RunConfigError


def _pair(pid="p1", block=1, **over):
    return {"paper_id": pid, "title": "T " + pid, "citation_bin": "0-2", "field": "medicine", "block_id": block, "part": "tune",
            "gold": "A. One", "greedy": "B. Two; C. Three", "forward_gold": -10.0, "forward_greedy": -12.0,
            "n_tokens_gold": 4, "n_tokens_greedy": 7, "n_gold_names": 1, "n_greedy_names": 2, "n_dup_greedy": 0,
            "cut_off": False, "greedy_m": 0, **over}


POOL = [{"paper_id": "p1", "title": "T p1", "field": "medicine", "citation_bin": "0-2", "block_id": 1, "part": "tune"},
        {"paper_id": "c1", "title": "Other one", "field": "medicine", "citation_bin": "0-2", "block_id": 2, "part": "build"},
        {"paper_id": "c2", "title": "Other two", "field": "medicine", "citation_bin": "0-2", "block_id": 1, "part": "build"}]


def _scored(examples, sums):
    """``sums``: {(side, title_id): (sum_logp, n_tokens)}; equal per-token values."""
    out = []
    for e in examples:
        total, n = sums[(e["side"], e["title_id"])]
        out.append({**e, "title_logps": [total / n] * n, "sum_logp": total, "mean_logp": total / n, "n_tokens": n})
    return out


def test_examples_are_one_per_paper_side_and_title_and_mark_the_same_block():
    examples = build_examples([_pair()], {"p1": ["c1", "c2"]}, POOL)
    assert [e["example_id"] for e in examples] == ["p1|gold|p1", "p1|gold|c1", "p1|gold|c2", "p1|greedy|p1", "p1|greedy|c1", "p1|greedy|c2"]
    assert [e["own_title"] for e in examples[:3]] == [True, False, False] and [e["same_block"] for e in examples[:3]] == [True, False, True]
    assert examples[0]["candidate_text"] == "A. One" and examples[3]["candidate_text"] == "B. Two; C. Three"
    report = control_report([_pair()], {"p1": ["c1", "c2"]}, POOL, 3)
    assert report == {"asked": 3, "papers_with_all": 0, "papers_with_fewer": 1, "papers_with_none": 0, "control_titles": 2,
                      "control_titles_of_the_same_block": 1}
    with pytest.raises(RunConfigError):
        control_report([_pair()], {"p1": ["p1"]}, POOL, 3)                       # the paper's own title as a control


def test_the_differences_and_the_title_specific_part():
    pair = _pair()
    examples = build_examples([pair], {"p1": ["c1", "c2"]}, POOL)
    sums = {("gold", "p1"): (-20.0, 5), ("greedy", "p1"): (-26.0, 5),            # own title: gold ahead by 6 (1.2 a token)
            ("gold", "c1"): (-30.0, 10), ("greedy", "c1"): (-32.0, 10),          # control of another block: ahead by 2 (0.2 a token)
            ("gold", "c2"): (-40.0, 4), ("greedy", "c2"): (-20.0, 4)}            # control of the same block: left out by default
    scored = _scored(examples, sums)
    check_scored(examples, scored)
    row = paper_table([pair], scored, drop_same_block=True)[0]
    assert row["D_F"] == pytest.approx(2.0) and row["D_F_tok"] == pytest.approx(-10 / 5 + 12 / 8)
    assert row["D_R"] == pytest.approx(6.0) and row["D_R_ctrl"] == pytest.approx(2.0) and row["specific"] == pytest.approx(4.0)
    assert row["D_R_tok"] == pytest.approx(1.2) and row["D_R_ctrl_tok"] == pytest.approx(0.2) and row["specific_tok"] == pytest.approx(1.0)
    assert row["n_controls"] == 1
    kept = paper_table([pair], scored, drop_same_block=False)[0]
    assert kept["n_controls"] == 2 and kept["D_R_ctrl"] == pytest.approx((2.0 - 20.0) / 2)
    fsums = {("gold", "p1"): (-10.0, 5), ("greedy", "p1"): (-12.0, 8), ("gold", "c1"): (-11.0, 5), ("greedy", "c1"): (-11.5, 8),
             ("gold", "c2"): (-1.0, 5), ("greedy", "c2"): (-9.0, 8)}
    frow = paper_table([pair], scored, drop_same_block=True, forward_scored=_scored(examples, fsums))[0]
    assert frow["D_F_ctrl"] == pytest.approx(0.5) and frow["F_specific"] == pytest.approx(2.0 - 0.5)       # D_F is BiPO's saved 2.0
    assert frow["D_F_ctrl_tok"] == pytest.approx(-11 / 5 + 11.5 / 8) and row["F_specific"] is None
    alone = paper_table([pair], _scored(build_examples([pair], {}, POOL), sums), drop_same_block=True)[0]
    assert alone["D_R"] == pytest.approx(6.0) and alone["specific"] is None and alone["n_controls"] == 0


def test_groups_summary_and_cross():
    pairs = [_pair("p1", 1), _pair("p2", 2, n_greedy_names=1, greedy_m=1, cut_off=True, forward_gold=-15.0)]
    pool = POOL + [{"paper_id": "p2", "title": "T p2", "field": "medicine", "citation_bin": "0-2", "block_id": 2, "part": "tune"}]
    examples = build_examples(pairs, {"p1": ["c1"], "p2": ["c1"]}, pool)
    sums = {("gold", "p1"): (-20.0, 5), ("greedy", "p1"): (-26.0, 5), ("gold", "p2"): (-20.0, 5), ("greedy", "p2"): (-18.0, 5),
            ("gold", "c1"): (-30.0, 10), ("greedy", "c1"): (-32.0, 10)}
    table = paper_table(pairs, _scored(examples, sums), drop_same_block=False)
    assert "greedy list longer" in groups_of(table[0]) and "lists of equal length" in groups_of(table[1])
    assert "greedy answer cut off" in groups_of(table[1]) and "greedy answer names a true author" in groups_of(table[1])
    summary = {(s["group"], s["quantity"]): s for s in summarize(table, n_boot=200, seed=1, level=0.95)}
    assert summary[("all", "D_R")]["n"] == 2 and summary[("all", "D_R")]["mean"] == pytest.approx((6.0 - 2.0) / 2)
    assert summary[("all", "D_R")]["share_above_0"] == 0.5 and summary[("lists of equal length", "specific")]["mean"] == pytest.approx(-4.0)
    cells = {(c["first"], c["second"], c["first_favours_gold"], c["second_favours_gold"]): c["papers"] for c in cross(table)}
    assert cells[("D_F", "specific", True, True)] == 1 and cells[("D_F", "specific", False, False)] == 1


def test_a_scorer_that_drops_or_breaks_an_example_is_refused():
    examples = build_examples([_pair()], {"p1": ["c1"]}, POOL)
    sums = {("gold", "p1"): (-20.0, 5), ("greedy", "p1"): (-26.0, 5), ("gold", "c1"): (-30.0, 10), ("greedy", "c1"): (-32.0, 10)}
    scored = _scored(examples, sums)
    with pytest.raises(RunConfigError):
        check_scored(examples, scored[:-1])
    with pytest.raises(RunConfigError):
        check_scored(examples, [{**scored[0], "title_logps": [float("nan")] * 5}, *scored[1:]])
    with pytest.raises(RunConfigError):
        check_scored(examples, [{**scored[0], "sum_logp": -1.0}, *scored[1:]])
