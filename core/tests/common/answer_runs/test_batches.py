"""shared_core.common.answer_runs.batches (copied with gen_select/tests/common/test_batches.py, 2026-11-13): a resume
after a stop in the middle of a batch keeps the complete batches, answers the cut one again
and writes no row twice; a row outside the plan stops the run; a new row without the step's columns is never written."""

import json

import pytest

from shared_core.common.answer_runs import batches
from shared_core.common.answer_runs.rows import RowSchemaError

COLUMNS = dict.fromkeys(("paper_id", "sample_index", "batch_index", "text"), "")


def test_a_resume_redraws_a_batch_cut_in_the_middle_and_writes_no_row_twice(tmp_path):
    planned = batches.plan_batches([({"paper_id": p}, j) for p in "xyz" for j in range(2)], 4)   # 4, 2 rows
    key = lambda it: (it[0]["paper_id"], it[1])  # noqa: E731
    calls = []

    def answer(b, batch):
        calls.append(b)
        return [{"paper_id": p["paper_id"], "sample_index": j, "batch_index": b, "text": f"draw {len(calls)}"}
                for p, j in batch]

    file = tmp_path / "samples.jsonl"
    full, cut = answer(0, planned[0]), answer(1, planned[1])
    file.write_text("".join(json.dumps(r) + "\n" for r in full) + json.dumps(cut[0]) + "\n" + '{"paper_id": "z", "sam',
                    encoding="utf-8")                      # batch 0 complete, batch 1: one row and a torn line
    calls.clear()
    assert batches.append_batches(file, planned, key, answer, "test", COLUMNS) == 1 and calls == [1]
    rows = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
    assert sorted(key((r, r["sample_index"])) for r in rows) == sorted(key(it) for b in planned for it in b)
    assert [r["text"] for r in rows if r["batch_index"] == 1] == ["draw 1", "draw 1"]    # drawn again, whole
    file.write_text(file.read_text(encoding="utf-8") + json.dumps({**rows[0], "batch_index": 7}) + "\n", encoding="utf-8")
    with pytest.raises(batches.RunConfigError):                                      # a row outside the plan
        batches.append_batches(file, planned, key, answer, "test", COLUMNS)


def test_a_row_of_another_paper_in_a_planned_batch_stops_the_run(tmp_path):
    planned = batches.plan_batches([({"paper_id": "x"}, 0), ({"paper_id": "x"}, 1)], 2)
    file = tmp_path / "samples.jsonl"
    file.write_text(json.dumps({"paper_id": "q", "sample_index": 0, "batch_index": 0}) + "\n", encoding="utf-8")
    with pytest.raises(batches.RunConfigError):
        batches.append_batches(file, planned, lambda it: (it[0]["paper_id"], it[1]), lambda b, batch: [], "test", COLUMNS)


@pytest.mark.parametrize("row", [{"paper_id": "x", "sample_index": 0, "batch_index": 0, "texts": ["a"]},   # "text" renamed
                                 {"paper_id": "x", "sample_index": 0, "batch_index": 0, "text": "a", "seed": 1}])  # extra
def test_a_row_without_exactly_the_steps_columns_is_never_written(tmp_path, row):
    planned = batches.plan_batches([({"paper_id": "x"}, 0)], 1)
    file = tmp_path / "samples.jsonl"
    with pytest.raises(RowSchemaError):
        batches.append_batches(file, planned, lambda it: (it[0]["paper_id"], it[1]), lambda b, batch: [row], "test",
                               COLUMNS)
    assert file.read_text(encoding="utf-8") == ""


def test_a_line_torn_at_a_batch_boundary_is_cut_off_before_the_next_batch_is_appended(tmp_path):
    """A process stopped while writing the first row of batch 1, after batch 0 was complete: the file ends in a torn
    line and holds no row of batch 1, so no batch is partial; the torn tail must be cut off (read_jsonl_resume) before
    batch 1 is appended, else its first row would be glued onto the fragment (review of 2026-11-13: bipo's tune resume
    test was the only one to catch a missing repair)."""
    planned = batches.plan_batches([({"paper_id": p}, j) for p in "xy" for j in range(2)], 2)    # batch 0: x, batch 1: y
    key = lambda it: (it[0]["paper_id"], it[1])  # noqa: E731

    def answer(b, batch):
        return [{"paper_id": p["paper_id"], "sample_index": j, "batch_index": b, "text": "t"} for p, j in batch]
    file = tmp_path / "samples.jsonl"
    file.write_text("".join(json.dumps(r) + "\n" for r in answer(0, planned[0])) + '{"paper_id": "y", "sam',
                    encoding="utf-8")
    assert batches.append_batches(file, planned, key, answer, "test", COLUMNS) == 1
    rows = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]   # every line valid JSON
    assert [key((r, r["sample_index"])) for r in rows] == [key(it) for b in planned for it in b]

