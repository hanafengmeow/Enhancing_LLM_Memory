"""The questions of the recognize step (recognize/candidates.py): one Question a paper of the input, in its order,
holding the title and the year only (answer.cohort.method_view: no true author) and one Candidate a people option
(a spelling: its option number, its text as shown, its 0-based place); a confirmed empty pool gives a Question with no
candidate, and a paper with neither options nor a confirmed empty pool is refused. The binding itself is
common/pool_binding.py's (tests/common/test_pool_binding.py)."""

import pytest

from shared_core.common.runs import UpstreamError, run_ref
from shared_core.recognition.schema import Candidate, Question

from starts_choice.answer.cohort import method_view
from starts_choice.common.pool_binding import bind_people_pool
from starts_choice.recognize.candidates import questions

IDS = ["p1", "p2", "p3", "p4", "p5", "p6"]          # the papers of the input file (tests/conftest.PAPERS)


def _bind(people):
    return bind_people_pool(run_ref(people), "qwen3-32b", [people.parents[3] / "data" / "inputs" / "papers_tune.jsonl"], IDS)


def test_questions_carry_title_and_year_and_one_candidate_a_spelling(pool_run, input_rows, example):
    """One Question a paper of the input in its order (the empty pool included, with no candidate), its fields the title
    and the year only; one Candidate a people option: its option number, its text as shown, its 0-based place.
    "Ann Lee" and "A. Lee" stay two candidates."""
    bound = _bind(pool_run())
    papers = [method_view(r) for r in input_rows()]
    qs = questions(papers, bound["options"], bound["empty"])
    assert [q.question_id for q in qs] == IDS and all(isinstance(q, Question) for q in qs)
    assert qs[0].fields == {"title": papers[0]["title"], "year": papers[0]["year"]}
    assert qs[0].candidates == tuple(Candidate("p1", i + 1, t, i) for i, t in enumerate(example.POOL["p1"]))
    assert qs[3].candidates == ()                                         # p4: the confirmed empty pool
    assert not any(g in repr(qs) for g in example.GOLD_ONLY)


def test_questions_refuse_a_paper_with_neither_options_nor_a_confirmed_empty_pool(pool_run, input_rows):
    bound = _bind(pool_run())
    with pytest.raises(UpstreamError, match="p4"):
        questions([method_view(r) for r in input_rows()], bound["options"], [])
