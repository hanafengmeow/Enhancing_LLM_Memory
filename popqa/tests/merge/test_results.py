"""results.py of the merge step: the README lists every column of a row and of an option."""

from popqa.merge.results import OPTION_COLUMNS, OPTION_ROW_COLUMNS, run_readme


def test_the_readme_lists_every_column():
    text = run_readme({"run_id": "r", "status": "complete", "settings": {}, "written": {"merge": 1}})
    assert all(f"| {c} |" in text for c in OPTION_ROW_COLUMNS) and all(f"| options[].{c} |" in text for c in OPTION_COLUMNS)
