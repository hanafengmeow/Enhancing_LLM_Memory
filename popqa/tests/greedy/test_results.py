"""results.py of the greedy step: every column is explained once and the run's README lists each of them."""

from popqa.greedy.results import GREEDY_COLUMNS, GREEDY_FILE, run_readme


def test_the_readme_lists_every_column():
    card = {"run_id": "r", "status": "complete", "settings": {"n_texts": 3, "model": "qwen3-32b"}, "expected": {"greedy": 3},
            "written": {"greedy": 3}}
    text = run_readme(card)
    assert all(f"| {c} | {m} |" in text for c, m in GREEDY_COLUMNS.items()) and GREEDY_FILE in text
    assert all(m.strip() for m in GREEDY_COLUMNS.values()) and "text_id" in GREEDY_COLUMNS
