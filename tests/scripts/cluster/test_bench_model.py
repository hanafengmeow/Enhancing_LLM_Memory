"""The speed test's choice of candidate lists (scripts/cluster/bench_model.py): the real 20 lists of
candidates.jsonl when the file exists, else the multiple-choice options with a warning."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def bench():
    spec = importlib.util.spec_from_file_location("bench_model", ROOT / "scripts" / "cluster" / "bench_model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PAPERS = [{"paper_id": "p1"}, {"paper_id": "p2"}]
ITEMS = {"p1": {"options": [["A. One", "B. Two"], ["C. Three", "D. Four"], ["E. Five", "F. Six"], ["G. Seven", "H. Eight"]]},
         "p2": {"options": [["I. Nine"], ["J. Ten"], ["K. Eleven"], ["L. Twelve"]]}}


def test_the_real_candidate_lists_are_used_when_every_paper_has_a_row(bench, capsys):
    rows = {"p1": {"lists": [["A. One", "B. Two"]] + [[f"X{i}. Name", f"Y{i}. Name"] for i in range(19)]},
            "p2": {"lists": [["I. Nine"]] + [[f"Z{i}. Name"] for i in range(5)]}}
    cands, source = bench.candidate_lists(PAPERS, ITEMS, rows)
    assert [len(c) for c in cands] == [20, 6] and cands[0][0] == "A. One; B. Two" and cands[1][5] == "Z4. Name"
    assert "candidates.jsonl" in source and "6-20 lists" in source and "WARNING" not in capsys.readouterr().out
    long = {"p1": {"lists": [[f"N{i}. Name" for i in range(10)]]}, "p2": {"lists": [["I. Nine"]]}}
    cands, _ = bench.candidate_lists(PAPERS, ITEMS, long)
    assert cands[0][0].endswith("; et al.") and cands[0][0].count(";") == 8      # the gap stage's text: 8 names + et al.


def test_the_multiple_choice_options_stand_in_only_with_a_warning(bench, capsys):
    cands, source = bench.candidate_lists(PAPERS, ITEMS, {})
    assert cands == [["A. One; B. Two", "C. Three; D. Four", "E. Five; F. Six", "G. Seven; H. Eight"],
                     ["I. Nine", "J. Ten", "K. Eleven", "L. Twelve"]]
    assert "FALLBACK" in source and "does not exist" in capsys.readouterr().out
    cands, source = bench.candidate_lists(PAPERS, ITEMS, {"p1": {"lists": [["A. One", "B. Two"]]}})
    assert "FALLBACK" in source and "lacks 1 of 2 papers" in capsys.readouterr().out
