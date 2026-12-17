"""Pure selection rules over recognition scores (docs/discussions/codex/design/2026-12-16_name_selection_ab.md 7.1, 7.2).
No model, no gold answer, no file: the experiments pass the scores and the policy values (tau, seed) from their config.

    threshold   papers: every id with score >= tau, ties at tau taken whole, in id order; tau None selects nobody;
                with vote counts (scheme B) an id with 0 votes is never selected, even at tau 0
    tie_digest  sha256 hex of the UTF-8 compact JSON [seed, text_id, normal] (literal Unicode, no separator spaces)
    top1        PopQA: the largest score; among exact ties the smallest tie_digest; an all-zero pool is broken the
                same way and reported (tie_broken), never read as recognition; an empty pool picks None

Worked example: scores {1: 0.75, 2: 0.5, 3: 0.5, 4: 0.25}, tau 0.5 -> [1, 2, 3].
"""

from __future__ import annotations

import hashlib
import json
import math


def _check_finite(scores: dict) -> None:
    bad = {i: s for i, s in scores.items() if not math.isfinite(s)}
    if bad:
        raise ValueError(f"non-finite scores: {bad}")


def threshold(scores: dict[int, float], tau: float | None, min_votes: dict[int, int] | None) -> list[int]:
    """The ids with score >= tau (module docstring). ``min_votes``: each id's vote count, or None (scheme A)."""
    _check_finite(scores)
    if min_votes is not None:
        missing = set(scores) - set(min_votes)
        if missing:
            raise ValueError(f"no vote count for ids {sorted(missing)}")
    if tau is None:
        return []
    if not math.isfinite(tau):
        raise ValueError(f"tau {tau} is not finite")
    return sorted(i for i, s in scores.items() if s >= tau and (min_votes is None or min_votes[i] > 0))


def tie_digest(seed: int, text_id: str, normal: str) -> str:
    """sha256 hex of json.dumps([seed, text_id, normal], ensure_ascii=False, separators=(",", ":")) in UTF-8."""
    payload = json.dumps([seed, text_id, normal], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def top1(scores: dict[int, float], normals: dict[int, str], seed: int, text_id: str) -> dict:
    """{"pick": id or None, "top_score", "n_tied", "tie_broken"}: the largest score, exact ties to the smallest
    tie_digest of the option's normal. Refuses a missing normal, a non-finite score, and tied options whose normals
    (so digests) are equal: no rule would decide between them."""
    if not scores:
        return {"pick": None, "top_score": None, "n_tied": 0, "tie_broken": False}
    _check_finite(scores)
    missing = set(scores) - set(normals)
    if missing:
        raise ValueError(f"no normal for ids {sorted(missing)}")
    top = max(scores.values())
    tied = sorted(i for i, s in scores.items() if s == top)
    if len(tied) == 1:
        return {"pick": tied[0], "top_score": top, "n_tied": 1, "tie_broken": False}
    digests = {i: tie_digest(seed, text_id, normals[i]) for i in tied}
    if len(set(digests.values())) != len(tied):
        raise ValueError(f"text {text_id!r}: tied options with equal normals {[normals[i] for i in tied]}")
    return {"pick": min(tied, key=digests.__getitem__), "top_score": top, "n_tied": len(tied), "tie_broken": True}
