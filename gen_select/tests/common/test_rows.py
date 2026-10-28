"""rows.py: a row with a field missing or extra, or a nested item that does not fit, is refused; a fitting row passes;
the three readers of a step's rows (sample.iter_samples, greedy.load_greedy, group.iter_groups) refuse a row with a
field missing and read one with an extra field (the user, 2026-10-28)."""

import json

import pytest

from gen_select.common.rows import RowSchemaError, check_row
from gen_select.greedy.results import GREEDY_COLUMNS, GREEDY_FILE, load_greedy
from gen_select.group.results import FIELDS as GROUP_FIELDS, GROUPS_FILE, iter_groups
from gen_select.sample.results import SAMPLE_COLUMNS, SAMPLES_FILE, iter_samples
from shared_core.common.config import runs_dir
from shared_core.common.runs import write_run_card

FIELDS, ITEM = dict.fromkeys(("paper_id", "lists"), ""), dict.fromkeys(("list_id",), "")


def test_missing_extra_and_nested_fields_are_refused():
    assert check_row({"paper_id": "x", "lists": [{"list_id": 0}]}, FIELDS, "t", {"lists": ITEM})
    for bad in ({"paper_id": "x"}, {"paper_id": "x", "lists": [], "texts": []},
                {"paper_id": "x", "lists": [{"list_id": 0, "people": []}]}, ["x"]):
        with pytest.raises(RowSchemaError):
            check_row(bad, FIELDS, "t", {"lists": ITEM})
    assert check_row({"paper_id": "x", "lists": [], "texts": []}, FIELDS, "t", {"lists": ITEM}, extra_ok=True)


READERS = [("sample", SAMPLES_FILE, SAMPLE_COLUMNS, lambda ref: list(iter_samples(ref))),
           ("greedy", GREEDY_FILE, GREEDY_COLUMNS, load_greedy),
           ("group", GROUPS_FILE, GROUP_FIELDS, lambda ref: list(iter_groups(ref)))]


@pytest.mark.parametrize("step, out_name, fields, read", READERS, ids=[r[0] for r in READERS])
def test_a_row_with_a_field_missing_is_refused_one_with_an_extra_field_is_read(step, out_name, fields, read):
    d = runs_dir(step) / "missing-field"
    d.mkdir(parents=True)
    row = {key: [] for key in fields if key != "paper_id"}              # one field missing; nested lists empty
    (d / out_name).write_text(json.dumps(row) + "\n", encoding="utf-8")
    write_run_card(d, status="complete")
    with pytest.raises(RowSchemaError):
        read(f"{step}/missing-field")
    d = runs_dir(step) / "extra-field"
    d.mkdir(parents=True)
    row = {**{key: [] for key in fields}, "paper_id": "x", "dropped_column": 1}     # a column no longer listed
    (d / out_name).write_text(json.dumps(row) + "\n", encoding="utf-8")
    write_run_card(d, status="complete")
    assert read(f"{step}/extra-field") == [row]


def test_a_group_line_read_with_extra_fields_in_its_lists_and_people_is_read():
    from gen_select.group.results import LIST_FIELDS, PERSON_FIELDS
    d = runs_dir("group") / "nested-extra"
    d.mkdir(parents=True)
    line = {**{key: [] for key in GROUP_FIELDS}, "paper_id": "x",
            "lists": [{**{key: 0 for key in LIST_FIELDS}, "votes": 1}],
            "people": [{**{key: 0 for key in PERSON_FIELDS}, "alias": "y"}]}
    (d / GROUPS_FILE).write_text(json.dumps(line) + "\n", encoding="utf-8")
    write_run_card(d, status="complete")
    assert list(iter_groups("group/nested-extra")) == [line]
