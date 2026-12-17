"""The questions of the recognize step: one shared_core.recognition Question a paper of the input files, holding
the paper's title and year only, and one Candidate a people option (one name spelling, nothing merged): its option
number (from 1) as the candidate id, its text as the pool shows it, its 0-based place. "Ann Lee" and "A. Lee" are two
candidates."""

from __future__ import annotations

from shared_core.common.runs import UpstreamError
from shared_core.recognition.schema import Candidate, Question


def questions(papers: list[dict], options: dict[str, list[dict]], empty: list[str]) -> list[Question]:
    """The questions of ``papers`` (answer.cohort.method_view rows, in their order) over the bound pool's ``options``
    ({paper: option rows}); a paper of ``empty`` (a confirmed empty pool: common.pool_binding) has no candidate.
    UpstreamError for a paper with neither options nor a confirmed empty pool."""
    out, empty = [], set(empty)
    for p in papers:
        pid = p["paper_id"]
        if pid not in options and pid not in empty:
            raise UpstreamError(f"paper {pid} has no option in the bound pool and no confirmed empty pool")
        cands = tuple(Candidate(pid, o["option"], o["text"], i) for i, o in enumerate(options.get(pid, [])))
        out.append(Question(pid, {"title": p["title"], "year": p["year"]}, cands))
    return out
