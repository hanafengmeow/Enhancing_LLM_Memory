"""results.py: the two readers of a choose run refuse a run of another step and a row missing a column; the README
lists every column of both files."""

import json

import pytest

from gen_select.choose.results import (CHOICE_COLUMNS, CHOICES_FILE, PICK_COLUMNS, PICKS_FILE, iter_choices, iter_picks,
                                       run_readme)
from gen_select.common.rows import RowSchemaError
from shared_core.common.config import runs_dir
from shared_core.common.runs import UpstreamError, write_run_card


def _run(step, name, out_name, row):
    d = runs_dir(step) / name
    d.mkdir(parents=True)
    (d / out_name).write_text(json.dumps(row) + "\n", encoding="utf-8")
    write_run_card(d, status="complete")
    return f"{step}/{name}"


@pytest.mark.parametrize("out_name, columns, read", [(CHOICES_FILE, CHOICE_COLUMNS, iter_choices),
                                                     (PICKS_FILE, PICK_COLUMNS, iter_picks)])
def test_another_step_and_a_missing_column_are_refused(out_name, columns, read):
    full = {key: None for key in columns}
    with pytest.raises(UpstreamError):
        list(read(_run("select", f"not-choose-{out_name}", out_name, full)))
    with pytest.raises(RowSchemaError):
        list(read(_run("choose", f"missing-{out_name}", out_name, {k: v for k, v in full.items() if k != "paper_id"})))
    assert list(read(_run("choose", f"ok-{out_name}", out_name, full))) == [full]


def test_the_readme_explains_every_column():
    text = run_readme({"run_id": "r", "settings": {"question": "lists", "n_orders": 3}})
    assert all(f"| {k} |" in text for k in [*CHOICE_COLUMNS, *PICK_COLUMNS])
