"""results.py: iter_groups refuses a run of another step; a run made before the fields of ADDED (2026-11-11) is still
read, one that lacks an older field is not."""

import json

import pytest

from gen_select.common.rows import RowSchemaError
from gen_select.group.results import ADDED, FIELDS, LIST_FIELDS, PERSON_FIELDS, iter_groups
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
