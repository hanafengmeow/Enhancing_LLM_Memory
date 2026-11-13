"""The row schema of every file an experiment's step writes (copied from gen_select/src/gen_select/common/rows.py,
2026-11-13; the user, 2026-10-28: "Schema也写了"): a row holds the fields its step's results.py lists (gen_select's
SAMPLE_COLUMNS, GREEDY_COLUMNS, group FIELDS), and so does each item of a nested list (a group line's ``lists`` and
``people``). Checked when a step writes a row
(no field missing, none extra) and when a later step reads an upstream row (no field missing; an extra field is
allowed, so a finished run stays readable if a column is ever dropped from the list: the user, 2026-10-28), so a file
written by other code (a converter of another team's answers, an older version of a step) is refused at its first row
with a field missing instead of being read without it.

Field names only, no types and no schema version: the names are what a reader looks up, and the field dict in
results.py stays the one definition (its README table is printed from it)."""

from __future__ import annotations

from typing import Iterable, Iterator


class RowSchemaError(ValueError):
    """A row whose fields are not those its step's results.py lists."""


def check_row(row: dict, fields: dict, where: str, nested: dict | None = None, extra_ok: bool = False) -> dict:
    """``row`` when it has every field of ``fields`` and, unless ``extra_ok``, no other (and each item of ``row[name]``
    the same against ``nested[name]``); else RowSchemaError naming the missing and the extra fields and ``where``."""
    _check(row, fields, where, extra_ok)
    for name, item_fields in (nested or {}).items():
        for item in row[name]:
            _check(item, item_fields, f"{where}, {name}[]", extra_ok)
    return row


def checked_rows(rows: Iterable[dict], fields: dict, where: str, nested: dict | None = None) -> Iterator[dict]:
    """``rows`` as a later step reads them: each checked by ``check_row`` for missing fields (extra ones allowed)."""
    for row in rows:
        yield check_row(row, fields, where, nested, extra_ok=True)


def _check(row, fields: dict, where: str, extra_ok: bool) -> None:
    if not isinstance(row, dict):
        raise RowSchemaError(f"{where}: a row is {type(row).__name__}, not an object with the fields {list(fields)}")
    missing, extra = [f for f in fields if f not in row], [] if extra_ok else [f for f in row if f not in fields]
    if missing or extra:
        raise RowSchemaError(f"{where}: a row (paper {row.get('paper_id')!r}) has fields missing {missing} and extra "
                             f"{extra}; the step's results.py lists {list(fields)}")
