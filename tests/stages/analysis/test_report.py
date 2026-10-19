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


def test_examples_show_the_raw_answer_the_counts_and_the_note():
    from elm.stages.analysis.inputs import score_open
    from .conftest import open_row
    papers = {p["paper_id"]: p for p in toy_papers()}
    papers["p_near"]["authors"] = ["Albert Smith", "B. Jones"]      # a stored full first name: shown as "A. Smith"
    inp = Inputs(settings={}, papers=papers, open=score_open([open_row("p_near")], papers)[0])
    results = {"B3": EntryResult({}, ["p_near", "missing_paper"], {"p_near": ["near misses: J. Smith (true: Albert Smith)"]}),
               "B2": EntryResult({}, []), "C1": EntryResult({}, ["p_near"])}
    text = examples_text(inp, results)
    assert "### Title of p_near" in text and "true authors: Albert Smith; B. Jones" in text
    assert "- shown to the model as: A. Smith; B. Jones" in text
    assert "'J. Smith; B. Jones'" in text and "- near misses: J. Smith (true: Albert Smith)" in text
    assert "- the panel: parse class clean_list, M = 1, H = 1, U = 1, HR2 = 0.67, Info = 0.50" in text
    assert "(unknown title)" in text and "(no open answer)" in text and "(no paper shows it)" in text
    assert "## C1" not in text
    assert "the panel" not in text.split("(unknown title)")[1]      # no scored row: no counts line
    assert examples_text(Inputs(settings={}, papers=papers), results).count("(no open answer)") == 2


def test_the_run_readme_explains_every_column_from_the_stage_readme():
    from elm.stages.analysis.report import column_meanings, files_text
    from elm.stages.analysis.results import WRITTEN_COLUMNS
    meanings = column_meanings()
    for name, cols in WRITTEN_COLUMNS.items():
        for c in cols:
            assert c in meanings, (name, c)
    assert meanings["named_share"][0] == "a1.csv" and meanings["named_share"][1].startswith("Share of papers with M >= 1")
    assert meanings["n_R0_R1"][0] == "a2.csv"                      # a row naming several columns gives each its own entry
    lines = files_text({"A1": EntryResult({"a1.csv": pd.DataFrame({"bin": ["all"], "n": [3]})})})
    assert "`a1.csv`:" in lines and "| `named_share` | Share of papers with M >= 1 (at least one true author named). |" in lines
    assert "| `bin` | Citation bin, or `all` (every paper). |" in lines
    # a column defined for several files is explained by the row that names the file (kind: d2.csv, e4.csv, e5_settings.csv)
    from elm.stages.analysis.report import meaning_of
    assert meaning_of("kind", "d2.csv").startswith("Multiple-choice kind")
    assert meaning_of("kind", "e4.csv").startswith("`real`") and "`random`" in meaning_of("kind", "e5_settings.csv")
    assert meaning_of("n", "a1.csv").startswith("Papers in the row") and meaning_of("n", "e5.csv").startswith("Papers of the group")


def test_readme_says_partial_and_skipped():
    card = {"run_id": "x", "settings": {"filter_run": "filter/f", "compare_run": None}, "one_line_result": "1 entries"}
    t = pd.DataFrame({"bin": ["all"], "n": [3]})
    text = readme_text(card, {"A1": EntryResult({"a1.csv": t})}, {"C3": "no noise re-run"},
                       {"filter_status": "started", "n_papers": 3})
    assert "partial: 3 papers" in text and "- C3: no noise re-run" in text and "`a1.csv`" in text
