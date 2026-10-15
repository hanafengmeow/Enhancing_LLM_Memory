"""What an analysis run writes for the reader (stages/analysis/report.py): examples.md shows each example paper's
title, true authors and raw answer (a paper without an answer or title does not break it), README.md says partial
and lists the skipped entries."""

import pandas as pd

from elm.stages.analysis.inputs import EntryResult, Inputs
from elm.stages.analysis.report import QUESTIONS, examples_text, readme_text
from elm.stages.analysis.results import ENTRIES

from .conftest import toy_papers


def test_every_entry_has_its_question():
    assert set(QUESTIONS) == set(ENTRIES)


def test_examples_show_the_raw_answer_and_the_note():
    papers = {p["paper_id"]: p for p in toy_papers()}
    inp = Inputs(settings={}, papers=papers, open=pd.DataFrame({"paper_id": ["p_near"], "generated_text": ["J. Smith; B. Jones"]}))
    results = {"B3": EntryResult({}, ["p_near", "missing_paper"], {"p_near": ["near misses: J. Smith (true: A. Smith)"]}),
               "B2": EntryResult({}, []), "C1": EntryResult({}, ["p_near"])}
    text = examples_text(inp, results)
    assert "### Title of p_near" in text and "true authors: A. Smith; B. Jones" in text
    assert "'J. Smith; B. Jones'" in text and "- near misses: J. Smith (true: A. Smith)" in text
    assert "(unknown title)" in text and "(no open answer)" in text and "(no paper shows it)" in text
    assert "## C1" not in text


def test_readme_says_partial_and_skipped():
    card = {"run_id": "x", "settings": {"filter_run": "filter/f", "compare_run": None}, "one_line_result": "1 entries"}
    t = pd.DataFrame({"bin": ["all"], "n": [3]})
    text = readme_text(card, {"A1": EntryResult({"a1.csv": t})}, {"C3": "no noise re-run"},
                       {"filter_status": "started", "n_papers": 3})
    assert "partial: 3 papers" in text and "- C3: no noise re-run" in text and "`a1.csv`" in text
