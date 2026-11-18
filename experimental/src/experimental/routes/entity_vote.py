"""Entity voting on a stored pool (a baseline, after ReWiSe's entity pooling; agreed with Codex 2026-11-18): pool the
names over a question's branches, count each name once per branch, and return the names a fixed rule keeps, instead of
returning one whole branch.

Everything here is answer-free: names come from the panel's splitter (answer_names), a name's identity is its shown
key (surname + first initial, shared_core.authorship.names.shown_key), and the surface form returned for a key is its
most frequent form in the pool (ties: first seen). Gold enters only when the emitted list is scored.

Rules (fixed in the experiment file):
  share:<x>   keys named in at least a share x of the pool's units (x = 0.5: at least half, an exact half included)
  top:<n>     the n keys named in the most units (ties: first seen)
A unit is a branch (the main read) or a distinct text (the sensitivity read: forced starts often converge on one text).
"""

from __future__ import annotations

from collections import Counter

from shared_core.authorship.metrics.panel import answer_names
from shared_core.authorship.names import shown_key, valid_key

UNITS = ("branches", "texts")


def pool_names(cands: list[dict]) -> tuple[dict[str, dict], dict[str, int]]:
    """Per key: {"branches", "texts" (units naming it), "forms" (Counter of surface forms), "first" (order seen),
    "cands" (the candidate ids naming it: ``candidate`` or the position)};
    and the pool's number of units: {"branches": len(cands), "texts": distinct texts}."""
    out, texts_of = {}, {}
    for i, c in enumerate(cands):
        keys = {}
        for n in answer_names(c["text"], c["finish_reason"]):
            k = shown_key(n)
            if valid_key(k):
                keys.setdefault(k, n)
        text = c["text"].strip()
        for k, form in keys.items():
            if k not in out:
                out[k] = {"branches": 0, "texts": 0, "forms": Counter(), "first": len(out), "cands": set()}
            out[k]["branches"] += 1
            out[k]["cands"].add(c.get("candidate", i))
            out[k]["forms"][form] += 1
            if text not in texts_of.setdefault(k, set()):
                texts_of[k].add(text)
                out[k]["texts"] += 1
    return out, {"branches": len(cands), "texts": len({c["text"].strip() for c in cands})}


def representative(entry: dict) -> str:
    """The key's most frequent surface form; ties go to the form seen first (Counter keeps insertion order)."""
    best = max(entry["forms"].values())
    return next(f for f, n in entry["forms"].items() if n == best)


def emit(names: dict[str, dict], units: dict[str, int], rule: str, unit: str = "branches") -> list[str]:
    """The names a rule keeps, most voted first."""
    if unit not in UNITS:
        raise ValueError(f"unknown unit {unit!r}")
    kind, value = rule.split(":")
    ranked = sorted(names.items(), key=lambda kv: (-kv[1][unit], kv[1]["first"]))
    if kind == "share":
        keep = [e for _, e in ranked if e[unit] / units[unit] >= float(value)]
    elif kind == "top":
        keep = [e for _, e in ranked[: int(value)]]
    else:
        raise ValueError(f"unknown rule {rule!r}")
    return [representative(e) for e in keep]
