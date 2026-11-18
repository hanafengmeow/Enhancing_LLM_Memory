"""Prediction 1 of the early-commitment hypothesis (docs/discussions/codex/design/
2026-11-17_claude_are_we_searching_or_pushing.md): when an intervention turns an answer that names no true author into
one that does (rescued), does it change the answer's first name, and is the true author then the first name? When it
breaks a correct answer (lost), was greedy's first name the true one, and did it change?

Per paper and comparison (reference answer -> intervened answer, both scored against the true authors):

    status            rescued (ref M = 0, new M > 0), lost (ref M > 0, new M = 0), both0, both_pos
    first_changed     the first names differ (keyed as "initial. surname", shared_core.authorship.names.shown_key)
    new_first_true    the intervened answer's first name is a true author
    ref_first_true    the reference answer's first name is a true author
    first_true_pos    the position (1-based) of the first true author in the intervened answer, else 0

A name list with no name has no first name: first_changed is then True when exactly one side has a first name.
"""

from __future__ import annotations

from shared_core.authorship.metrics.panel import answer_matches
from shared_core.authorship.names import initial_surname, shown_key

STATUSES = ("rescued", "lost", "both0", "both_pos")


def read_answer(gold: list[str], text: str, finish_reason: str | None) -> dict:
    m = answer_matches(gold, text, finish_reason)
    matched_names = {n for n, _ in m["pairs"]}
    names = m["names"]
    first = shown_key(initial_surname(names[0])) if names else None
    pos = next((i + 1 for i, n in enumerate(names) if n in matched_names), 0)
    return {"m": len(m["pairs"]), "first": first, "first_true": bool(names) and names[0] in matched_names,
            "first_true_pos": pos, "n_names": len(names)}


def compare(gold: list[str], ref: tuple[str, str | None], new: tuple[str, str | None]) -> dict:
    a, b = read_answer(gold, *ref), read_answer(gold, *new)
    status = ("rescued" if a["m"] == 0 and b["m"] > 0 else "lost" if a["m"] > 0 and b["m"] == 0
              else "both0" if a["m"] == 0 else "both_pos")
    return {"status": status, "first_changed": a["first"] != b["first"], "new_first_true": b["first_true"],
            "ref_first_true": a["first_true"], "first_true_pos": b["first_true_pos"], "ref_m": a["m"], "new_m": b["m"],
            "ref_names": a["n_names"], "new_names": b["n_names"]}


def summarize(rows: list[dict], keys: tuple[str, ...]) -> list[dict]:
    """Per group of ``keys`` and status: papers, share with the first name changed, share whose new first name is
    true, share whose reference first name was true, the median position of the first true author when there is one."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for g, rs in sorted(groups.items()):
        for st in STATUSES:
            s = [r for r in rs if r["status"] == st]
            if not s:
                continue
            pos = sorted(r["first_true_pos"] for r in s if r["first_true_pos"] > 0)
            out.append({**dict(zip(keys, g)), "status": st, "papers": len(s),
                        "first_changed": sum(r["first_changed"] for r in s) / len(s),
                        "new_first_true": sum(r["new_first_true"] for r in s) / len(s),
                        "ref_first_true": sum(r["ref_first_true"] for r in s) / len(s),
                        "median_first_true_pos": pos[len(pos) // 2] if pos else ""})
    return out
