"""rows.py: a row with a field missing or extra, or a nested item that does not fit, is refused; a fitting row passes."""

import pytest

from gen_select.common.rows import RowSchemaError, check_row

FIELDS, ITEM = dict.fromkeys(("paper_id", "lists"), ""), dict.fromkeys(("list_id",), "")


def test_missing_extra_and_nested_fields_are_refused():
    assert check_row({"paper_id": "x", "lists": [{"list_id": 0}]}, FIELDS, "t", {"lists": ITEM})
    for bad in ({"paper_id": "x"}, {"paper_id": "x", "lists": [], "texts": []},
                {"paper_id": "x", "lists": [{"list_id": 0, "people": []}]}, ["x"]):
        with pytest.raises(RowSchemaError):
            check_row(bad, FIELDS, "t", {"lists": ITEM})
