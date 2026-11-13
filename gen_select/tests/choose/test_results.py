"""results.py: the reader of a choose run refuses a run of another step and a row missing a column; the README lists
every column."""

import json

import pytest

from gen_select.choose.results import CHOICE_COLUMNS, CHOICES_FILE, iter_choices, run_readme
from shared_core.common.answer_runs.rows import RowSchemaError
from shared_core.common.config import runs_dir
from shared_core.common.runs import UpstreamError, write_run_card


def _run(step, name, row):
    d = runs_dir(step) / name
    d.mkdir(parents=True)
    (d / CHOICES_FILE).write_text(json.dumps(row) + "\n", encoding="utf-8")
    write_run_card(d, status="complete")
    return f"{step}/{name}"


def test_another_step_and_a_missing_column_are_refused():
    full = {key: None for key in CHOICE_COLUMNS}
    with pytest.raises(UpstreamError):
        list(iter_choices(_run("select", "not-choose", full)))
    with pytest.raises(RowSchemaError):
        list(iter_choices(_run("choose", "missing", {k: v for k, v in full.items() if k != "shown"})))
    assert list(iter_choices(_run("choose", "ok", full))) == [full]


def test_the_readme_explains_every_column():
    text = run_readme({"run_id": "r", "settings": {"question": "lists", "n_orders": 3, "seed": 42}})
    assert all(f"| {k} |" in text for k in CHOICE_COLUMNS) and "seed 42" in text
