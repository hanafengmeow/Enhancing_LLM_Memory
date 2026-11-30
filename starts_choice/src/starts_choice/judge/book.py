"""The files of a judge run while it is written: every answer received (calls.jsonl), every accepted verdict
(verdicts.jsonl), every event of a submitted batch (batches.jsonl). Each row is appended and flushed at once, so a run
that stops keeps what it has and a resumed run knows what was asked, what came back and which batches are still open
(pipeline.py's docstring: nothing is paid for twice)."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from shared_core.common.answer_runs.rows import check_row
from shared_core.common.files import jsonl_line, read_jsonl_resume
from shared_core.common.runs import RunConfigError, run_ref

from .answers import parse_answer
from .results import BATCH_COLUMNS, BATCHES_FILE, CALL_COLUMNS, CALLS_FILE, STEP, VERDICT_COLUMNS, VERDICTS_FILE


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Book:
    """The run's three files and what they say: the papers that have their verdict, the answers each paper has
    received, the batches still open. Every row is appended and flushed at once (module docstring)."""

    def __init__(self, run_dir: Path, ids: list[str], pool: str, n_candidates: dict[str, int]):
        self.dir, self.ids, self.pool, self.n = run_dir, ids, pool, n_candidates
        known = set(ids)
        verdicts = read_jsonl_resume(run_dir / VERDICTS_FILE)            # a torn last line is cut off the file
        calls = read_jsonl_resume(run_dir / CALLS_FILE)
        events = read_jsonl_resume(run_dir / BATCHES_FILE)
        stray = [r["paper_id"] for r in (*verdicts, *calls) if r["paper_id"] not in known]
        if stray or len({r["paper_id"] for r in verdicts}) != len(verdicts):
            raise RunConfigError(f"{run_ref(run_dir)}: its files hold a paper twice or papers that are not in this run's plan "
                                 f"({stray[:3]}): they were written with another paper list")
        self.done = {r["paper_id"] for r in verdicts}
        self.attempts = Counter(r["paper_id"] for r in calls)
        self.answered = {(r["paper_id"], r["source"]) for r in calls}    # so a batch read twice records each request once
        self.events = events

    def _append(self, name: str, row: dict, columns: dict) -> None:
        with open(self.dir / name, "a", encoding="utf-8") as f:
            f.write(jsonl_line(check_row(row, columns, f"{name} ({STEP})")))
            f.flush()

    def record(self, pid: str, source: str, got: dict | None, error: str | None = None) -> bool:
        """One answer received for a paper (``got``: client.completion's dict; None with ``error`` when the request gave
        no answer): its row of calls.jsonl, and, when it passes ``parse_answer``, the paper's row of verdicts.jsonl.
        Returns whether it was accepted."""
        self.attempts[pid] += 1
        self.answered.add((pid, source))
        labels = names = why = None
        if got is None:
            why = f"no answer: {error}"
        else:
            try:
                labels, names = parse_answer(got["text"], self.n[pid])
            except ValueError as e:
                why = f"{e} (finish_reason {got['finish_reason']})"
        got = got or {"text": None, "model": None, "id": None, "finish_reason": None, "usage": {}}
        self._append(CALLS_FILE, {"paper_id": pid, "attempt": self.attempts[pid], "source": source, "accepted": why is None,
                                  "why": why, "raw": got["text"], "judge_model": got["model"], "response_id": got["id"],
                                  "finish_reason": got["finish_reason"], "usage": got["usage"], "error": error}, CALL_COLUMNS)
        if why is not None:
            return False
        self._append(VERDICTS_FILE, {"paper_id": pid, "pool": self.pool, "n_candidates": self.n[pid], "labels": labels,
                                     "names": names, "raw": got["text"], "judge_model": got["model"], "response_id": got["id"],
                                     "finish_reason": got["finish_reason"], "usage": got["usage"],
                                     "attempts": self.attempts[pid], "source": source}, VERDICT_COLUMNS)
        self.done.add(pid)
        return True

    def event(self, event: str, key: str, batch_id: str | None = None, paper_ids: list[str] | None = None,
              status: str | None = None, request_counts: dict | None = None, usage: dict | None = None) -> None:
        row = {"event": event, "key": key, "batch_id": batch_id, "paper_ids": paper_ids, "time": _now(), "status": status,
               "request_counts": request_counts, "usage": usage}
        self._append(BATCHES_FILE, row, BATCH_COLUMNS)
        self.events.append(row)

    def batches(self) -> dict[str, dict]:
        """Each submission by its key: ``{"paper_ids", "batch_id" (None: its id never came back), "fetched", "dropped"
        (it did not reach the service: refused by it, or declared gone by the user)}``."""
        out: dict[str, dict] = {}
        for e in self.events:
            b = out.setdefault(e["key"], {"paper_ids": None, "batch_id": None, "fetched": False, "dropped": False})
            if e["event"] == "submitting":
                b["paper_ids"] = e["paper_ids"]
            elif e["event"] == "submitted":
                b["batch_id"] = e["batch_id"]
            elif e["event"] == "fetched":
                b["fetched"] = True
            elif e["event"] == "dropped":
                b["dropped"] = True
        return out
