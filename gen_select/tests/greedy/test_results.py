"""results.py: load_greedy reads a complete greedy run's answers and refuses a run of another step, an incomplete run
and a run without its answers file (never an empty baseline in silence); a row with a column of GREEDY_COLUMNS missing is
refused, one with an extra field is read."""

import json

import pytest

from gen_select.greedy.results import GREEDY_COLUMNS, GREEDY_FILE, load_greedy
from shared_core.common.answer_runs.rows import RowSchemaError
from shared_core.common.config import runs_dir
from shared_core.common.files import compress_jsonl
from shared_core.common.runs import UpstreamError, write_run_card

ROW = {"paper_id": "x", "batch_index": 0, "text": "A. B", "finish_reason": "stop", "n_tokens": 3}


def _run(step, name, status="complete", rows=(ROW,), compress=False):
    d = runs_dir(step) / name
    d.mkdir(parents=True)
    if rows is not None:
        (d / GREEDY_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        if compress:
            compress_jsonl(d / GREEDY_FILE)
    write_run_card(d, status=status)
    return f"{step}/{name}"


def test_a_complete_greedy_run_is_read_plain_or_compressed():
    assert load_greedy(_run("greedy", "ok")) == [ROW]
    assert load_greedy(_run("greedy", "packed", compress=True)) == [ROW]


@pytest.mark.parametrize("ref", [lambda: _run("sample", "other-step"), lambda: _run("greedy", "half", status="started"),
                                 lambda: _run("greedy", "no-file", rows=None)])
def test_a_wrong_upstream_is_refused(ref):
    with pytest.raises(UpstreamError):
        load_greedy(ref())


def test_a_row_with_a_field_missing_is_refused_one_with_an_extra_field_is_read():
    """The reader's row check (shared_core.common.answer_runs.rows; the user, 2026-10-28): a finished run stays
    readable when a column is dropped later, a row without a column of GREEDY_COLUMNS is never read."""
    d = runs_dir("greedy") / "missing-field"
    d.mkdir(parents=True)
    row = {key: [] for key in GREEDY_COLUMNS if key != "paper_id"}              # one field missing; nested lists empty
    (d / GREEDY_FILE).write_text(json.dumps(row) + "\n", encoding="utf-8")
    write_run_card(d, status="complete")
    with pytest.raises(RowSchemaError):
        load_greedy("greedy/missing-field")
    d = runs_dir("greedy") / "extra-field"
    d.mkdir(parents=True)
    row = {**{key: [] for key in GREEDY_COLUMNS}, "paper_id": "x", "dropped_column": 1}     # a column no longer listed
    (d / GREEDY_FILE).write_text(json.dumps(row) + "\n", encoding="utf-8")
    write_run_card(d, status="complete")
    assert load_greedy("greedy/extra-field") == [row]
