"""results.py: iter_groups refuses a run of another step; a run made before the fields of ADDED (2026-11-11) is still
read, one that lacks an older field is not; a line with an extra field, also in its lists and people, is read."""

import json

import pytest

from gen_select.group.results import ADDED, FIELDS, GROUPS_FILE, LIST_FIELDS, PERSON_FIELDS, iter_groups
from shared_core.common.answer_runs.rows import RowSchemaError
from shared_core.common.config import runs_dir
from shared_core.common.runs import UpstreamError, write_run_card


def test_a_run_of_another_step_is_refused():
    d = runs_dir("sample") / "not-a-group-run"
    d.mkdir(parents=True)
    (d / "groups.jsonl").write_text("{}\n", encoding="utf-8")
    write_run_card(d, status="complete")
    with pytest.raises(UpstreamError):
        list(iter_groups("sample/not-a-group-run"))


def _run(name, line):
    d = runs_dir("group") / name
    d.mkdir(parents=True)
    (d / "groups.jsonl").write_text(json.dumps(line) + "\n", encoding="utf-8")
    write_run_card(d, status="complete")
    return f"group/{name}"


def test_a_run_made_before_the_added_fields_is_read_and_an_older_field_missing_is_refused():
    assert ADDED == {None: ("people_ranks",), "lists": ("total_logp",), "people": ("n_answers", "total_logp")}
    old = {**{k: 0 for k in FIELDS if k not in ADDED[None]},
           "lists": [{k: 0 for k in LIST_FIELDS if k not in ADDED["lists"]}],
           "people": [{k: 0 for k in PERSON_FIELDS if k not in ADDED["people"]}]}
    assert list(iter_groups(_run("before-added", old))) == [old]
    for name, broken in (("no-ranks", {k: v for k, v in old.items() if k != "ranks"}),
                         ("no-mean-logp", {**old, "lists": [{k: 0 for k in old["lists"][0] if k != "mean_logp"}]}),
                         ("no-spellings", {**old, "people": [{k: 0 for k in old["people"][0] if k != "spellings"}]})):
        with pytest.raises(RowSchemaError):
            list(iter_groups(_run(name, broken)))


def _read(ref):
    return list(iter_groups(ref))


def test_a_row_with_a_field_missing_is_refused_one_with_an_extra_field_is_read():
    """The reader's row check (shared_core.common.answer_runs.rows; the user, 2026-10-28): a finished run stays
    readable when a column is dropped later, a row without a column of FIELDS is never read."""
    d = runs_dir("group") / "missing-field"
    d.mkdir(parents=True)
    row = {key: [] for key in FIELDS if key != "paper_id"}              # one field missing; nested lists empty
    (d / GROUPS_FILE).write_text(json.dumps(row) + "\n", encoding="utf-8")
    write_run_card(d, status="complete")
    with pytest.raises(RowSchemaError):
        _read("group/missing-field")
    d = runs_dir("group") / "extra-field"
    d.mkdir(parents=True)
    row = {**{key: [] for key in FIELDS}, "paper_id": "x", "dropped_column": 1}     # a column no longer listed
    (d / GROUPS_FILE).write_text(json.dumps(row) + "\n", encoding="utf-8")
    write_run_card(d, status="complete")
    assert _read("group/extra-field") == [row]


def test_a_group_line_read_with_extra_fields_in_its_lists_and_people_is_read():
    d = runs_dir("group") / "nested-extra"
    d.mkdir(parents=True)
    line = {**{key: [] for key in FIELDS}, "paper_id": "x",
            "lists": [{**{key: 0 for key in LIST_FIELDS}, "votes": 1}],
            "people": [{**{key: 0 for key in PERSON_FIELDS}, "alias": "y"}]}
    (d / GROUPS_FILE).write_text(json.dumps(line) + "\n", encoding="utf-8")
    write_run_card(d, status="complete")
    assert list(iter_groups("group/nested-extra")) == [line]
