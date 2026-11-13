"""shared_core.common.answer_runs.rows (copied with the first test of gen_select/tests/common/test_rows.py,
2026-11-13): a row with a field missing or extra, or a nested item that does not fit, is refused; a fitting row passes;
with ``extra_ok`` an extra field is read. (gen_select's test of its three readers stays there: core does not
import an experiment.)"""

import pytest

from shared_core.common.answer_runs.rows import RowSchemaError, check_row, checked_rows

FIELDS, ITEM = dict.fromkeys(("paper_id", "lists"), ""), dict.fromkeys(("list_id",), "")


def test_missing_extra_and_nested_fields_are_refused():
    assert check_row({"paper_id": "x", "lists": [{"list_id": 0}]}, FIELDS, "t", {"lists": ITEM})
    for bad in ({"paper_id": "x"}, {"paper_id": "x", "lists": [], "texts": []},
                {"paper_id": "x", "lists": [{"list_id": 0, "people": []}]}, ["x"]):
        with pytest.raises(RowSchemaError):
            check_row(bad, FIELDS, "t", {"lists": ITEM})
    assert check_row({"paper_id": "x", "lists": [], "texts": []}, FIELDS, "t", {"lists": ITEM}, extra_ok=True)


def test_checked_rows_reads_extra_fields_and_refuses_a_missing_one():
    rows = [{"paper_id": "x", "lists": [], "texts": []}]
    assert list(checked_rows(rows, FIELDS, "t")) == rows
    with pytest.raises(RowSchemaError, match="missing \\['lists'\\]"):
        list(checked_rows([{"paper_id": "x"}], FIELDS, "t"))
