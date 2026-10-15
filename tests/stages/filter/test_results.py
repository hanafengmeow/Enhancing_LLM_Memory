"""What a filter run leaves for the later stages (elm.stages.filter.results): the loaders on the real runs, and the
multiple-choice loader's refusals on hand-written rows."""

import json

import pytest

from elm.common.config import runs_dir
from elm.common.runs import UpstreamError
from elm.stages.filter import results

REAL = "filter/2026-10-05_qwen3-32b_full"
needs_real = pytest.mark.skipif(not (runs_dir("filter") / "2026-10-05_qwen3-32b_full").is_dir(),
                                reason="the Qwen3-32B filter run is not on this machine")


@pytest.mark.real_data
@needs_real
def test_list_runs_finds_the_runs_with_both_answer_files():
    names = [p.name for p in results.list_runs()]
    assert "2026-10-05_qwen3-32b_full" in names and names == sorted(names)


@pytest.mark.real_data
@needs_real
def test_load_groups_and_answers_by_run_id():
    groups = results.load_paper_groups(REAL)
    assert len(groups) == 9108 and tuple(groups.columns) == results.GROUP_COLUMNS
    assert set(groups["group"]) <= {results.KNOWS_BUT_CANT_SAY, results.KNOWS_AND_SAYS, results.DOES_NOT_KNOW}
    assert set(groups["group_strict"]) <= {results.KNOWS_BUT_CANT_SAY, results.KNOWS_AND_SAYS, results.DOES_NOT_KNOW,
                                           results.NOT_MEASURED}
    some = groups["paper_id"].head(3).tolist()
    answers = results.load_open_answers(REAL, paper_ids=some)
    assert set(answers) == set(some) and all(isinstance(t, str) for t in answers.values())


def _orders(pid, kind):
    return [{"paper_id": pid, "kind": kind, "order_index": k, "probs": [0.7, 0.1, 0.1, 0.1], "mass": 1.0} for k in range(4)]


def _write(folder, rows):
    folder.mkdir()
    (folder / results.MC_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return folder


def test_the_multiple_choice_loader_reads_one_kind_or_every_kind(tmp_dir):
    run = _write(tmp_dir / "fine", _orders("a", "team") + _orders("a", "coauthor") + _orders("b", "team"))
    assert [r["paper_id"] for r in results.load_measure_mc(run)] == ["a"] * 4 + ["b"] * 4        # team, the default
    assert len(results.load_measure_mc(run, "coauthor")) == 4 and results.load_measure_mc(run, "team_b") == []
    assert len(results.load_measure_mc(run, kind=None)) == 12


def test_an_order_written_twice_is_refused_for_every_kind(tmp_dir):
    """LAB-M1: the same (paper, kind, order_index) twice -- a coauthor order here -- makes the file unusable for
    every reader, whatever kind it reads: no row can be preferred (the report kept the last, the label called
    the paper incomplete). The same order index under two kinds is no repeat."""
    rows = _orders("a", "team") + _orders("a", "coauthor") + _orders("a", "coauthor")[2:3]
    run = _write(tmp_dir / "twice", rows)
    for kind in ("team", "coauthor", None):
        with pytest.raises(UpstreamError, match=r"twice: 1 rows of mc_results.jsonl repeat .*\('a', 'coauthor', 2\)"):
            results.load_measure_mc(run, kind)
    old = _write(tmp_dir / "old", [{"paper_id": "a", "mode": "random_field", "shuffle": 0}])
    with pytest.raises(UpstreamError, match="old-format multiple choice"):
        results.load_measure_mc(old)
