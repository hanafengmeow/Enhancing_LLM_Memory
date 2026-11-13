"""Answers written one batch at a time, resumable by batch: the batches are planned from the item list alone, so a
resumed run forms the same batches; a batch counts as done only when the file holds all of its rows; a batch cut off
while it was written (a torn last line, or some of its rows) is removed and answered again; a row that does not fit
the plan stops the run; a row whose fields are not the step's columns stops it before it is written (rows.py). Copied
from gen_select/src/gen_select/common/batches.py (2026-11-13), where the greedy and the sampled answers use it, so a
second experiment's generation (bipo's tune step) is resumable the same way."""

from __future__ import annotations

import time
from pathlib import Path

from ..files import jsonl_line, read_jsonl_resume, temp_file_for
from .rows import check_row
from ..runs import RunConfigError


def plan_batches(items: list, batch_size: int) -> list[list]:
    """``items`` in order, cut into batches of ``batch_size`` (the last one shorter)."""
    return [items[b:b + batch_size] for b in range(0, len(items), batch_size)]


def key_of_row(row: dict) -> tuple:
    """The key of a written row: (paper id,) for a greedy row, (paper id, sample index) for a sampled one."""
    return (row["paper_id"],) if "sample_index" not in row else (row["paper_id"], row["sample_index"])


def count_rows(file: Path) -> int:
    return sum(1 for _ in read_jsonl_resume(file)) if file.exists() else 0


def append_batches(file: Path, batches: list[list], key_of, answer, label: str, columns: dict, row_key=key_of_row) -> int:
    """Append the rows of every batch not yet complete in ``file``; returns how many batches were answered now.

    ``key_of(item)`` is the key a row carries for an item (with its ``batch_index``), ``row_key(row)`` the same key read
    from a written row (default ``key_of_row``: the greedy and the sample rows); ``answer(index, batch)`` returns
    the rows of one batch, in the order of its items. A batch is complete when the file holds exactly its keys; a
    batch holding only some of them (a process stopped while writing it) is removed, through a temporary file and a
    rename, and answered again. A row whose batch or key is not in the plan stops the run (RunConfigError); a new row
    whose fields are not ``columns`` (the step's results.py) stops it before its batch is written (RowSchemaError)."""
    planned = [[key_of(it) for it in batch] for batch in batches]
    rows = read_jsonl_resume(file)                        # a torn last line is cut off the file
    held: dict[int, list] = {}
    for r in rows:
        b = r.get("batch_index")
        key = row_key(r)
        if not isinstance(b, int) or not 0 <= b < len(planned) or key not in planned[b]:
            raise RunConfigError(f"{file}: a row ({key}, batch {b}) is not in this run's plan: the file was written with "
                                 "another paper list, batch size or sample count")
        held.setdefault(b, []).append(key)
    complete = {b for b, keys in held.items() if sorted(keys) == sorted(planned[b])}
    partial = set(held) - complete
    if partial:
        tmp = temp_file_for(file)
        tmp.write_text("".join(jsonl_line(r) for r in rows if r["batch_index"] in complete), encoding="utf-8")
        tmp.replace(file)
        print(f"[{label}] batches {sorted(partial)} were written only in part: removed, answered again")
    todo = [b for b in range(len(batches)) if b not in complete]
    print(f"[{label}] {len(todo)} of {len(batches)} batches to answer")
    if not todo:
        return 0                                          # never open (and so never create) the file with nothing to add
    start = time.time()
    with open(file, "a", encoding="utf-8") as f:
        for n, b in enumerate(todo, 1):
            out = [check_row(r, columns, f"{file.name} ({label})") for r in answer(b, batches[b])]
            f.write("".join(jsonl_line(r) for r in out))
            f.flush()
            if n % 10 == 0 or n == len(todo):
                print(f"[{label}] {n}/{len(todo)} batches, {(time.time() - start) / n:.1f} s a batch")
    return len(todo)
