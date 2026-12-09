"""results.py of the choose step: the README lists every column."""

from popqa.choose.results import CHOICE_COLUMNS, run_readme


def test_the_readme_lists_every_column():
    text = run_readme({"run_id": "r", "status": "complete", "settings": {}, "written": {"choose": 1}})
    assert all(f"| {c} |" in text for c in CHOICE_COLUMNS)
