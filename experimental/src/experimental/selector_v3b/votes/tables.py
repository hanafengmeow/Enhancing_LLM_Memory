"""Stage B2, the audit and the vote table of one paper's stored windows (design note 2026-12-18_selector_v3_inputs.md,
B2).

    audit_windows  a paper's stored windows against its pool, the schedule and the parser; the counts
    wilson         the score interval of a vote rate
    vote_table     per candidate: votes, appearances and rate exactly as the existing parser scores them
                   (comparative.vote_scores), then, apart, the alternate denominator and the diagnostics

A candidate's state is never folded into its rate: measured (a voting window showed the name; its rate may be a
measured zero), abstained (no window that showed it voted and at least one answered NO_MATCH), no_valid_reply (no
window that showed it voted or abstained: every one was cut at its budget, empty, mixed or without an exact name),
and, for a view without a complete B cell, unavailable (features.py writes NaN). A NO_MATCH window is an exposure
and, like every non-voting window, stays in the denominator m of the parser's rate. Every row carries its paper, its
K and, when the caller gives it, its model, so a table is joined only to the item it was built for.

Worked example: pool Ann Lee, Bob Kay, A. Lee (n = m = 3, three windows); replies "Ann Lee", "NO_MATCH" and a reply
cut at its budget -> Ann Lee: b_votes 1, b_appearances 3, b_rate 1/3 (the parser's), alt_voting_appearances 1,
alt_voting_rate 1.0; Bob Kay: b_rate 0.0, alt_voting_rate 0.0, measured. Had every reply been NO_MATCH: b_rate 0.0,
alt_voting_rate None, abstained.
"""

from __future__ import annotations

import math

from shared_core.recognition import comparative, grouping
from shared_core.recognition.schema import VOTING_STATUSES, WINDOW_STATUSES

from .. import contract

PARSE_FIELDS = ("status", "picked", "unmatched", "repeats")
NO_VALID_REPLY = "no_valid_reply"       # shown, never in a window that voted or abstained (module docstring)


def _pool(paper: dict) -> tuple[list, list, int]:
    ids, texts, n = list(paper["candidate_ids"]), list(paper["texts"]), paper["n_candidates"]
    sizes = (len(ids), len(texts), len(set(ids)), len(set(texts)))
    if sizes != (n, n, n, n) or bool(paper["empty_pool"]) != (n == 0):
        raise contract.ContractError(f"paper {paper['paper_id']}: its row is not a pool (n_candidates {n}; ids, texts "
                                     f"and their distinct counts {sizes}; empty_pool {paper['empty_pool']})")
    return ids, texts, n


def audit_windows(paper: dict, rows: list[dict], settings: dict, k: int) -> dict:
    """The audit of one paper's stored windows (papers.jsonl / windows.jsonl rows): every status of WINDOW_STATUSES
    counted (zeros included), repeated and unmatched fields counted apart, and per pool place the appearances, the
    exposures (all windows that showed it, abstaining ones too) and the count in each display position. Refused
    (ContractError): a row of another paper, windows other than exactly 0 .. n-1 (a missing or a re-run row),
    members that are not the schedule's (grouping.schedule of n, group_size, seed, the paper and ``k``),
    candidate_ids or shown texts that are not the pool's at those members, picked positions that repeat or leave
    the window, a stored parse that is not comparative.parse_reply's. An empty pool has no window."""
    pid = paper["paper_id"]
    ids, texts, n = _pool(paper)
    m = min(n, settings["group_size"])
    if n == 0 and rows:
        raise contract.ContractError(f"paper {pid}: {len(rows)} window(s) for an empty pool")
    if any(r["paper_id"] != pid for r in rows):
        raise contract.ContractError(f"paper {pid}: a window of another paper")
    got = sorted(r["window"] for r in rows)
    if got != list(range(n)):
        raise contract.ContractError(f"paper {pid}: windows {got[:12]} are not exactly 0 .. {n - 1} (a missing or a "
                                     "re-run row)")
    plan = grouping.schedule(n, settings["group_size"], settings["seed"], pid, k)
    statuses = dict.fromkeys(WINDOW_STATUSES, 0)
    positions, abstained, repeated, unmatched = [[0] * m for _ in range(n)], [0] * n, 0, 0
    for r in rows:
        where, members = f"paper {pid} window {r['window']}", list(r["members"])
        if members != list(plan[r["window"]]):
            raise contract.ContractError(f"{where}: members {members} are not the schedule's {list(plan[r['window']])}")
        if list(r["candidate_ids"]) != [ids[p] for p in members]:
            raise contract.ContractError(f"{where}: candidate_ids {r['candidate_ids']} are not the pool's")
        if list(r["shown"]) != [texts[p] for p in members]:
            raise contract.ContractError(f"{where}: shown texts are not the pool's at its members")
        picked = list(r["picked"])
        if len(set(picked)) != len(picked) or any(not 0 <= j < m for j in picked):
            raise contract.ContractError(f"{where}: picked positions {picked} repeat or leave 0 .. {m - 1}")
        try:
            parsed = comparative.parse_reply(r["text"], r["finish_reason"], r["shown"], settings["reply_format"],
                                             settings["empty_reply"])
        except ValueError as e:
            raise contract.ContractError(f"{where}: {e}") from e
        stored = {"status": r["status"], **{f: list(r[f]) for f in PARSE_FIELDS[1:]}}
        if stored != parsed:
            raise contract.ContractError(f"{where}: the stored parse {stored} is not the parser's {parsed}")
        statuses[parsed["status"]] += 1
        repeated, unmatched = repeated + len(parsed["repeats"]), unmatched + len(parsed["unmatched"])
        for j, p in enumerate(members):
            positions[p][j] += 1
            abstained[p] += parsed["status"] == "abstain"
    appearances = [sum(row) for row in positions]
    balanced = all(c == 1 for row in positions for c in row)       # every place once in each position, m times in all
    if not balanced:
        raise contract.ContractError(f"paper {pid}: a place is not shown once in each of the {m} positions")
    return {"paper_id": pid, "empty_pool": n == 0, "n": n, "m": m, "windows": len(rows), "statuses": statuses,
            "voting_windows": sum(statuses[s] for s in VOTING_STATUSES), "repeated_fields": repeated,
            "unmatched_fields": unmatched, "appearances": appearances, "exposures": list(appearances),
            "abstain_exposures": abstained, "position_exposures": positions, "balanced": balanced}


def wilson(votes: int, m: int, z: float) -> tuple[float, float]:
    """The Wilson score interval of ``votes`` of ``m`` at ``z``; exactly 0 below for no vote and 1 above for all."""
    if m < 1 or not 0 <= votes <= m:
        raise contract.ContractError(f"{votes} votes of {m} appearances is not a rate")
    p, scale = votes / m, 1.0 + z * z / m
    centre = (p + z * z / (2 * m)) / scale
    half = z * math.sqrt(p * (1.0 - p) / m + z * z / (4 * m * m)) / scale
    return (0.0 if votes == 0 else centre - half), (1.0 if votes == m else centre + half)


def vote_table(paper: dict, rows: list[dict], settings: dict, k: int, *, model: str | None = None) -> list[dict]:
    """One row per candidate in pool order, after audit_windows: the view it belongs to (``item_id``, ``k``,
    ``model`` or None when the caller does not name it), ``b_votes``, ``b_appearances`` (m) and ``b_rate`` as
    comparative.vote_scores gives them (non-voting windows stay in m), the rate's Wilson interval, the ``state``
    (measured, abstained or no_valid_reply) with the windows behind it (``abstain_exposures``,
    ``unusable_exposures``), and apart from them the alternate (``alt_voting_*``: the windows that voted as the
    denominator; its rate None when there is none), the picks per display position and the mean reply-order rank of
    its picks (None when never picked). [] for an empty pool."""
    audit = audit_windows(paper, rows, settings, k)
    ids, texts, n = _pool(paper)
    m = audit["m"]
    if n == 0:
        return []
    core = comparative.vote_scores([{f: r[f] for f in ("window", "members", "status", "picked")} for r in rows], n, m)
    seen, picks, ranks = [0] * n, [[0] * m for _ in range(n)], [[] for _ in range(n)]
    for r in rows:
        if r["status"] in VOTING_STATUSES:
            for p in r["members"]:
                seen[p] += 1
            for rank, j in enumerate(r["picked"]):
                picks[r["members"][j]][j] += 1
                ranks[r["members"][j]].append(rank)
    out = []
    for c in core:
        p = c["place"]
        if sum(picks[p]) != c["votes"]:
            raise contract.ContractError(f"paper {paper['paper_id']} place {p}: {sum(picks[p])} picks counted, the "
                                         f"parser scores {c['votes']} votes")
        low, high = wilson(c["votes"], c["appearances"], settings["wilson_z"])
        abstain = audit["abstain_exposures"][p]
        state = contract.MEASURED if seen[p] else contract.ABSTAINED if abstain else NO_VALID_REPLY
        out.append({"item_id": paper["paper_id"], "k": k, "model": model,
                    "candidate_id": ids[p], "text": texts[p], "place": p, "state": state,
                    "abstain_exposures": abstain, "unusable_exposures": c["appearances"] - seen[p] - abstain,
                    "b_votes": c["votes"], "b_appearances": c["appearances"], "b_rate": c["score"],
                    "b_rate_low": low, "b_rate_high": high, "alt_voting_votes": c["votes"],
                    "alt_voting_appearances": seen[p], "alt_voting_rate": c["votes"] / seen[p] if seen[p] else None,
                    "position_exposures": audit["position_exposures"][p], "position_picks": picks[p],
                    "pick_rank_mean": sum(ranks[p]) / len(ranks[p]) if ranks[p] else None})
    return out
