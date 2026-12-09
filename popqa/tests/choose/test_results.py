"""results.py of the choose step: the README lists every column."""

from popqa.choose.results import CHOICE_COLUMNS, run_readme


def test_the_readme_lists_every_column():
    text = run_readme({"run_id": "r", "status": "complete", "settings": {}, "written": {"choose": 1}})
    assert all(f"| {c} |" in text for c in CHOICE_COLUMNS)


def test_the_readme_names_the_run_s_own_number_of_orders():
    """Code review of ba142b50: the README said "up to 4 orders" for the 8-order full run."""
    text = run_readme({"run_ref": "choose/x", "status": "complete", "settings": {"n_orders": 8}})
    assert "up to 8 orders" in text and "up to 4" not in text and "0 .. up to 3" not in text
