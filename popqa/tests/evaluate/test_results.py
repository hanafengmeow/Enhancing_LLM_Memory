"""results.py of the evaluate step: the README lists every summary column."""

from popqa.evaluate.results import SUMMARY_COLUMNS, run_readme


def test_the_readme_lists_every_column():
    text = run_readme({"run_id": "r", "status": "complete", "settings": {}, "written": {"evaluate": 1}})
    assert all(f"| {c} |" in text for c in SUMMARY_COLUMNS)
