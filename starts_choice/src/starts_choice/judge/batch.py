"""The batch way of asking (pipeline.py, ``mode: batch``): the papers submitted as batches (``submit_batches``), the
wait for the open batches and the reading of their results (``collect_batches``), and the check that a finished
batch's results are all there before anything is recorded (``batch_entries``). Every batch's events go into the run's
book (book.py), so a stopped run knows which batches the service holds and never submits their papers again.
"""

from __future__ import annotations

import json
import time
import uuid
from collections import Counter

from . import client
from .book import Book
from .results import STEP


def submit_batches(book: Book, bodies: dict[str, dict], model: str, net: client.Net, batch_size: int) -> None:
    """The papers of ``bodies`` submitted as batches of ``batch_size`` requests, each written to batches.jsonl before
    it leaves (submitting) and when its id is known (submitted). A submit the service refused (a 4xx: it holds
    nothing) is written as dropped before the error is raised; one that may have been taken stays unconfirmed."""
    pids = list(bodies)
    for start in range(0, len(pids), batch_size):
        chunk, key = pids[start:start + batch_size], uuid.uuid4().hex[:12]
        book.event("submitting", key, paper_ids=chunk)
        try:
            out = client.submit_batch(model, [{"custom_id": pid, "body": bodies[pid]} for pid in chunk], net)
        except client.JudgeCallError as e:
            if e.taken is False:
                book.event("dropped", key, status=f"refused by the service: {e}"[:300])
            raise
        book.event("submitted", key, batch_id=out["id"], status=out.get("status"), request_counts=out.get("request_counts"))
        print(f"[{STEP}] batch {out['id']} submitted: {len(chunk)} papers")


def batch_entries(batch_id: str, papers: list[str], state: dict, net: client.Net) -> dict[str, dict]:
    """The results of a finished batch by paper, read whole and checked against the batch's own counts BEFORE anything
    is recorded (code review P1): they must be exactly ``completed + failed`` entries, each of another paper of this
    batch. Else nothing is recorded and the run stops (client.JudgeCallError): a paper whose result was not read is
    never taken for unanswered and bought again. A finished batch whose counts are not there (no whole numbers
    ``total``, ``completed``, ``failed``, or a total that is not the batch's papers) is refused the same way: counts
    read as 0 would take every paper for unanswered (code review N1)."""
    counts = state.get("request_counts")
    whole = lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= 0
    if not isinstance(counts, dict) or not all(whole(counts.get(k)) for k in ("total", "completed", "failed")) \
            or counts["total"] != len(papers):
        raise client.JudgeCallError(
            f"batch {batch_id} is {state.get('status')} but its request_counts ({counts}) do not say how its {len(papers)} "
            "requests ended. Nothing was recorded; the same command reads the batch again")
    expected = counts["completed"] + counts["failed"]
    entries = client.batch_results(batch_id, net) if expected else []
    ids = [e.get("custom_id") for e in entries]
    if len(ids) != expected or len(set(ids)) != len(ids) or not set(ids) <= set(papers):
        raise client.JudgeCallError(
            f"batch {batch_id}: {len(ids)} results read ({len(set(ids))} different papers, {len(set(ids) - set(papers))} not of "
            f"this batch), the service counts {expected} (completed + failed of {counts}). Nothing was recorded; the same "
            "command reads the batch again")
    return dict(zip(ids, entries))


def collect_batches(book: Book, net: client.Net, poll_seconds: float, unknown_looks: int) -> None:
    """Wait for every open batch and record its results (``batch_entries``): one answer a request; a request the
    service reports as failed, and a request without a result in a batch that is done (the batch failed, expired or
    was cancelled, or its counts say so), count as an answer that did not come (an attempt of the paper). A request
    already recorded from this batch is not recorded again (a run killed before the batch's fetched row was written).
    A batch the service does not know after ``unknown_looks`` looks stops the run."""
    open_ = {key: b for key, b in book.batches().items() if b["batch_id"] and not b["fetched"]}
    unknown = Counter()
    while open_:
        for key, b in list(open_.items()):
            bid = b["batch_id"]
            state = client.get_batch(bid, net)
            if state is None:
                unknown[key] += 1
                if unknown[key] >= unknown_looks:
                    raise client.JudgeCallError(f"batch {bid} is not known to the service after {unknown_looks} looks")
                continue
            if state.get("status") not in client.BATCH_DONE:
                continue
            by_paper = batch_entries(bid, b["paper_ids"], state, net)
            for pid in b["paper_ids"]:
                if pid in book.done or (pid, bid) in book.answered:
                    continue
                e = by_paper.get(pid)
                body = ((e or {}).get("response") or {}).get("body") or {}
                if e is None:
                    book.record(pid, bid, None, error=f"no result for this request (the batch is {state['status']})")
                elif e.get("error") or not body.get("choices"):
                    book.record(pid, bid, None, error=json.dumps(e.get("error") or body)[:500])
                else:
                    book.record(pid, bid, client.completion(body))
            book.event("fetched", key, batch_id=bid, status=state["status"], request_counts=state.get("request_counts"),
                       usage=state.get("usage"))
            print(f"[{STEP}] batch {bid} {state['status']}: {len(by_paper)} results")
            del open_[key]
        if open_:
            time.sleep(poll_seconds)
