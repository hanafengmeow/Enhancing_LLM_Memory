"""results.py of the answer step: every column of a row and of a candidate is explained once and the run's README
lists each of them."""

from popqa.answer.results import ANSWER_COLUMNS, CANDIDATE_COLUMNS, CANDIDATES_FILE, run_readme


def test_the_readme_lists_every_row_and_candidate_column():
    card = {"run_id": "r", "status": "complete", "settings": {"n_texts": 3}, "expected": {"answer": 3}, "written": {"answer": 3}}
    text = run_readme(card)
    assert all(f"| {c} |" in text for c in ANSWER_COLUMNS) and CANDIDATES_FILE in text
    assert all(f"| candidates[].{c} |" in text for c in CANDIDATE_COLUMNS)
    assert all(m.strip() for m in {**ANSWER_COLUMNS, **CANDIDATE_COLUMNS}.values())
