"""Tests for format_changing.common.examples."""

from __future__ import annotations

import copy
import pytest

from format_changing.common.examples import (
    FEWSHOT,
    FEWSHOT_ALT,
    FEWSHOT_IDS,
    POPQA_FEWSHOT,
    assert_zero_overlap,
    bibtex_name,
    paper_examples_for,
)
from format_changing.common.inputs import load_papers, load_popqa


def test_fewshot_constants_and_ids():
    assert len(FEWSHOT) == 3
    assert set(FEWSHOT_ALT) == {"bib3x1", "bib3x2", "bib3x3"}
    assert all(len(v) == 3 for v in FEWSHOT_ALT.values())
    assert FEWSHOT_IDS == frozenset({
        "66d890912381e2536d2dbc117a0ce59158c3be90",
        "7618c6ae2c05cd2b6ea24f6c2e4bfd26079bd5d6",
        "3d1f9a530e710fdd4e2313bda4c8a1f574e60ab6",
    })
    assert len(POPQA_FEWSHOT) == 3
    assert [e["qid"] for e in POPQA_FEWSHOT] == ["outside:1", "outside:12", "outside:4"]
    assert all(isinstance(e["year"], int) for e in FEWSHOT)
    assert all(isinstance(e["authors"], list) for e in FEWSHOT)
    for group in FEWSHOT_ALT.values():
        assert all(isinstance(e["year"], int) for e in group)
        assert all(isinstance(e["authors"], list) for e in group)


def test_bibtex_name_matches_minyan():
    assert bibtex_name("Tat-Seng Chua") == "Chua, Tat-Seng"
    assert bibtex_name("Paul T. Williams") == "Williams, Paul T."
    assert bibtex_name("Abdel-rahman Mohamed") == "Mohamed, Abdel-rahman"
    assert bibtex_name("Madonna") == "Madonna"


def test_paper_examples_for_prevents_self_leakage():
    for pid in FEWSHOT_IDS:
        examples, shot_set = paper_examples_for(pid)
        assert examples is FEWSHOT_ALT["bib3x1"]
        assert shot_set == "fewshot_alt_bib3x1"
        assert pid not in {e["paper_id"] for e in examples}

    examples, shot_set = paper_examples_for("non-example-paper-id")
    assert examples is FEWSHOT
    assert shot_set == "fewshot_main"


def test_assert_zero_overlap_real_inputs(real_inputs):
    papers = load_papers(real_inputs)
    popqa_rows = load_popqa(real_inputs)
    assert_zero_overlap(papers, popqa_rows)

    all_ids = [e["paper_id"] for e in FEWSHOT]
    for group in FEWSHOT_ALT.values():
        all_ids.extend(e["paper_id"] for e in group)
    assert len(set(all_ids)) == 12


def test_assert_zero_overlap_rejects_non_tune_example(real_inputs):
    papers = copy.deepcopy(load_papers(real_inputs))
    popqa_rows = load_popqa(real_inputs)
    target_id = next(iter(FEWSHOT_IDS))
    for p in papers:
        if p["paper_id"] == target_id:
            p["minyan_split"] = "test"
            break
    with pytest.raises(ValueError, match="minyan_split"):
        assert_zero_overlap(papers, popqa_rows)


def test_assert_zero_overlap_rejects_missing_example_paper(real_inputs):
    papers = [p for p in load_papers(real_inputs) if p["paper_id"] != FEWSHOT[0]["paper_id"]]
    popqa_rows = load_popqa(real_inputs)
    with pytest.raises(ValueError, match="not found"):
        assert_zero_overlap(papers, popqa_rows)


def test_assert_zero_overlap_rejects_popqa_question_collision(real_inputs):
    papers = load_papers(real_inputs)
    popqa_rows = [{"question": "who is the author of moby-dick?", "possible_answers": ["Other"]}]
    with pytest.raises(ValueError, match="question collides"):
        assert_zero_overlap(papers, popqa_rows)


def test_assert_zero_overlap_rejects_popqa_gold_collision(real_inputs):
    papers = load_papers(real_inputs)
    popqa_rows = [{"question": "Some unrelated question?", "possible_answers": ["Green"]}]
    with pytest.raises(ValueError, match="answer collides"):
        assert_zero_overlap(papers, popqa_rows)


def test_assert_zero_overlap_rejects_fewshot_alt_overlap(monkeypatch, real_inputs):
    papers = load_papers(real_inputs)
    popqa_rows = []
    bad_alt = dict(FEWSHOT_ALT)
    bad_alt["bib3x1"] = (FEWSHOT[0], *FEWSHOT_ALT["bib3x1"][1:])
    monkeypatch.setattr("format_changing.common.examples.FEWSHOT_ALT", bad_alt)
    with pytest.raises(ValueError, match="share paper_id"):
        assert_zero_overlap(papers, popqa_rows)
