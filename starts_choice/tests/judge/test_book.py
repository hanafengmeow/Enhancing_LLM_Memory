"""book.py: every answer received is written at once (accepted or not), an accepted one is the paper's verdict, the
attempts count over the files, and the batches' events say which are still open."""

import json

import pytest

from shared_core.common.files import iter_jsonl_resume
from shared_core.common.runs import RunConfigError

from starts_choice.judge.book import Book
from starts_choice.judge.results import BATCH_COLUMNS, CALL_COLUMNS, VERDICT_COLUMNS

from fakes import answer

GOT = {"text": answer(["names", "no_names"]), "finish_reason": "stop", "model": "m", "id": "gen-1", "usage": {"cost": 0.002}}


def _book(tmp_path, ids=("p1", "p2")):
    d = tmp_path / "data" / "runs" / "judge" / "2026-11-30_qwen3-32b_b"
    d.mkdir(parents=True, exist_ok=True)
    return Book(d, list(ids), "starts", {pid: 2 for pid in ids}), d


def test_every_answer_is_a_call_row_and_an_accepted_one_a_verdict(tmp_path):
    book, d = _book(tmp_path)
    assert book.record("p1", "sync", {**GOT, "text": "sorry"}) is False                       # refused: kept, with its usage
    assert book.record("p1", "sync", GOT) is True
    assert book.record("p2", "batch-1", None, error="no result for this request") is False    # no answer came
    calls = list(iter_jsonl_resume(d / "calls.jsonl"))
    assert all(list(r) == list(CALL_COLUMNS) for r in calls)
    assert [(r["paper_id"], r["attempt"], r["accepted"], r["source"]) for r in calls] == \
        [("p1", 1, False, "sync"), ("p1", 2, True, "sync"), ("p2", 1, False, "batch-1")]
    assert calls[0]["raw"] == "sorry" and calls[0]["usage"] == {"cost": 0.002} and "no JSON" in calls[0]["why"]
    assert calls[2]["raw"] is None and calls[2]["error"] == "no result for this request" and calls[2]["why"].startswith("no answer")
    (verdict,) = iter_jsonl_resume(d / "verdicts.jsonl")
    assert list(verdict) == list(VERDICT_COLUMNS) and verdict["labels"] == ["names", "no_names"] and verdict["attempts"] == 2
    assert book.done == {"p1"} and dict(book.attempts) == {"p1": 2, "p2": 1}
    assert book.answered == {("p1", "sync"), ("p2", "batch-1")}                               # which request of which batch is recorded
    again, _ = _book(tmp_path)                                                                # a resumed run reads the same state
    assert again.done == {"p1"} and dict(again.attempts) == {"p1": 2, "p2": 1} and again.answered == book.answered


def test_the_events_say_which_batches_are_open_and_which_never_got_an_id(tmp_path):
    book, d = _book(tmp_path, ("p1", "p2", "p3"))
    book.event("submitting", "k1", paper_ids=["p1", "p2"])
    book.event("submitted", "k1", batch_id="batch-1", status="validating", request_counts={"total": 2})
    book.event("submitting", "k2", paper_ids=["p3"])                                          # its id never came back
    assert book.batches() == {"k1": {"paper_ids": ["p1", "p2"], "batch_id": "batch-1", "fetched": False, "dropped": False},
                              "k2": {"paper_ids": ["p3"], "batch_id": None, "fetched": False, "dropped": False}}
    book.event("fetched", "k1", batch_id="batch-1", status="completed", usage={"cost": 0.01})
    book.event("dropped", "k2", status="the user: it never reached the service")
    assert book.batches()["k1"]["fetched"] and book.batches()["k2"]["dropped"] and not book.batches()["k2"]["batch_id"]
    events = list(iter_jsonl_resume(d / "batches.jsonl"))
    assert all(list(e) == list(BATCH_COLUMNS) and e["time"].endswith("Z") for e in events) and len(events) == 5
    assert _book(tmp_path, ("p1", "p2", "p3"))[0].batches() == book.batches()


def test_files_of_another_paper_list_or_with_a_paper_twice_are_refused(tmp_path):
    book, d = _book(tmp_path)
    book.record("p1", "sync", GOT)
    with pytest.raises(RunConfigError, match="not in this run's plan"):
        _book(tmp_path, ("p2", "p3"))
    with open(d / "verdicts.jsonl", "a") as f:
        f.write((d / "verdicts.jsonl").read_text())
    with pytest.raises(RunConfigError, match="hold a paper twice"):
        _book(tmp_path)
