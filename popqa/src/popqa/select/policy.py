"""One text's pick (design 7.2), ``pick``: top1 over its pool's scores (shared_core.recognition.selection.top1: the
largest score; exact ties to the smallest sha256 of [seed, text_id, normal], never option order or frequency).

    binary        the score of option i is its A row's L_yes - L_no
    comparative   votes / m per place (comparative.vote_scores: invalid and abstaining windows stay in the
                  denominator); a pool tied at zero votes still gets the digest pick, marked guessed, with its kind:
                  all_abstain (every window a valid NO_MATCH), abstain_and_failed (some NO_MATCH, the others empty,
                  truncated, mixed or invalid), all_failed (no valid reply at all)
    frequency     the same-pool control (design 7.5): an option's score is the number of distinct generations that
                  wrote it over K (frequency_rows), read like A's scores; a frequency pick is never a guess
    empty pool    an empty prediction (no option); rows for it are refused

Rows that do not cover the pool exactly (an option without its row, a missing window) are refused (ValueError): a
missing record is an error, never a zero score. Pool places are merge option numbers (candidates.pool_rows)."""

from __future__ import annotations

from shared_core.recognition.registry import method
from shared_core.recognition.selection import top1

ALL_ABSTAIN, ABSTAIN_AND_FAILED, ALL_FAILED = "all_abstain", "abstain_and_failed", "all_failed"
ABSTAIN = "abstain"
FREQUENCY = "frequency"


def _zero_vote(rows: list[dict]) -> str:
    statuses = {r["status"] for r in rows}
    if statuses == {ABSTAIN}:
        return ALL_ABSTAIN
    return ABSTAIN_AND_FAILED if ABSTAIN in statuses else ALL_FAILED


def _binary_scores(text_id: str, n: int, rows: list[dict]) -> dict[int, float]:
    ids = sorted(r["candidate_id"] for r in rows)
    if ids != list(range(n)):
        raise ValueError(f"text {text_id}: A rows for options {ids}, expected one for each of 0 .. {n - 1}")
    if any(r["score"] is None for r in rows):
        raise ValueError(f"text {text_id}: a score is missing (a NaN written as null)")
    return {r["candidate_id"]: float(r["score"]) for r in rows}


def frequency_rows(merge_row: dict, k: int) -> list[dict]:
    """The frequency control's rows of one text: per merge option, ``len(candidates) / k`` as its score."""
    return [{"question_id": merge_row["text_id"], "candidate_id": o["option"], "score": len(o["candidates"]) / k}
            for o in merge_row["options"]]


def pick(method_name: str, pool: dict, rows: list[dict], seed: int, group_size: int | None) -> dict:
    """The pick of one text (module docstring): ``{"n_options", "option", "text", "normal", "top_score", "n_tied",
    "tie_broken", "guessed", "empty_pool", "zero_vote"}``."""
    options, tid = pool["options"], pool["text_id"]
    n = len(options)
    if n == 0:
        if rows:
            raise ValueError(f"text {tid}: rows for an empty pool")
        return {"n_options": 0, "option": None, "text": None, "normal": None, "top_score": None, "n_tied": 0,
                "tie_broken": False, "guessed": False, "empty_pool": True, "zero_vote": None}
    zero = None
    if method_name in ("binary", FREQUENCY):
        scores = _binary_scores(tid, n, rows)
    elif method_name == "comparative":
        votes = method("comparative").vote_scores(rows, n, min(n, group_size))
        scores = {v["place"]: v["score"] for v in votes}
        if not any(v["votes"] for v in votes):
            zero = _zero_vote(rows)
    else:
        raise ValueError(f"unknown method {method_name!r}")
    t = top1(scores, {i: o["normal"] for i, o in enumerate(options)}, seed, tid)
    o = options[t["pick"]]
    return {"n_options": n, "option": o["option"], "text": o["text"], "normal": o["normal"], "top_score": t["top_score"],
            "n_tied": t["n_tied"], "tie_broken": t["tie_broken"], "guessed": zero is not None, "empty_pool": False,
            "zero_vote": zero}
