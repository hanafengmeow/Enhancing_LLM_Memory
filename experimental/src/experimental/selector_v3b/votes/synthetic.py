"""Synthetic papers and stored windows of scheme B, for the tests and the smoke check: built with the real schedule
(grouping.schedule) and the real parser (comparative.parse_reply), so they are what a run would have stored. No real
paper, no real name.

Worked example: ``basic(settings)`` is the pool of fixtures' p-basic (six names, fewer than a window holds) with
every window answered "Dee Roe; Ann Lee".
"""

from __future__ import annotations

from shared_core.recognition import comparative, grouping

SHORT = ["Ann Lee", "Bob Kay", "A. Lee", "Dee Roe", "Eve Fox", "Fay Orr"]          # p-basic's pool: n 6 < group size 8
LONG = [f"Rae {chr(65 + i)}. Sun" for i in range(13)]                              # n 13 > group size 8


def paper_row(pid: str, texts: list[str]) -> dict:
    """A papers.jsonl row: the pool in pool order, ids from 1."""
    return {"paper_id": pid, "n_candidates": len(texts), "candidate_ids": list(range(1, len(texts) + 1)),
            "texts": list(texts), "empty_pool": not texts}


def window_rows(paper: dict, k: int, reply_of, settings: dict) -> list[dict]:
    """The stored rows of every scheduled window, each reply given by ``reply_of(window, shown) -> (text, finish)``."""
    ids, texts = paper["candidate_ids"], paper["texts"]
    plan = grouping.schedule(len(texts), settings["group_size"], settings["seed"], paper["paper_id"], k)
    rows = []
    for i, w in enumerate(plan):
        shown = [texts[p] for p in w]
        text, why = reply_of(i, shown)
        parsed = comparative.parse_reply(text, why, shown, settings["reply_format"], settings["empty_reply"])
        rows.append({"paper_id": paper["paper_id"], "window": i, "batch_index": 0, "members": list(w),
                     "candidate_ids": [ids[p] for p in w], "shown": shown, "prompt_sha256": "0" * 64,
                     "prompt_tokens": 1, "budget": 1, "text": text, "token_ids": [], "token_logps": [],
                     "finish_reason": why, **parsed})
    return rows


def picker(empty_reply: str, *order: str):
    """A reply that copies, in the given order, the names of ``order`` that the window shows; the reserved reply for
    none."""
    def reply(_window, shown):
        hit = [n for n in order if n in shown]
        return ("; ".join(hit) if hit else empty_reply), "stop"
    return reply


def basic(settings: dict) -> tuple[dict, list[dict]]:
    """The short pool at K 8 with every window answered "Dee Roe; Ann Lee"."""
    paper = paper_row("p-basic", SHORT)
    return paper, window_rows(paper, 8, picker(settings["empty_reply"], "Dee Roe", "Ann Lee"), settings)
