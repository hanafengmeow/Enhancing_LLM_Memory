"""The row schema of every file a gen-select step writes (the user, 2026-10-28: "Schema也写了"): a row holds exactly the
fields its step's results.py lists (SAMPLE_COLUMNS, GREEDY_COLUMNS, group FIELDS), no field missing, none extra, and
the same for the items of a nested list (a group line's ``lists`` and ``people``). Checked when a step writes a row and
when a later step reads an upstream row, so a file written by other code (a converter of another team's answers, an
older version of a step) is refused at its first wrong row instead of being read with a field missing.

Field names only, no types and no schema version: the names are what a reader looks up, and the field dict in
results.py stays the one definition (its README table is printed from it)."""

from __future__ import annotations

from typing import Iterable, Iterator


class RowSchemaError(ValueError):
    """A row whose fields are not those its step's results.py lists."""


def check_row(row: dict, fields: dict, where: str, nested: dict | None = None) -> dict:
    """``row`` when its fields are exactly ``fields`` (and each item of ``row[name]`` exactly ``nested[name]``);
    else RowSchemaError naming the missing and the extra fields and ``where`` (the file or the step)."""
    _check(row, fields, where)
    for name, item_fields in (nested or {}).items():
        for item in row[name]:
            _check(item, item_fields, f"{where}, {name}[]")
    return row


def checked_rows(rows: Iterable[dict], fields: dict, where: str, nested: dict | None = None) -> Iterator[dict]:
    """``rows``, each checked by ``check_row`` as it is read."""
    for row in rows:
        yield check_row(row, fields, where, nested)


def _check(row, fields: dict, where: str) -> None:
    if not isinstance(row, dict):
        raise RowSchemaError(f"{where}: a row is {type(row).__name__}, not an object with the fields {list(fields)}")
    missing, extra = [f for f in fields if f not in row], [f for f in row if f not in fields]
    if missing or extra:
        raise RowSchemaError(f"{where}: a row (paper {row.get('paper_id')!r}) has fields missing {missing} and extra "
                             f"{extra}; the step's results.py lists {list(fields)}")
