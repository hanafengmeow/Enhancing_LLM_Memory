"""PopQA as explored transfer, schema and coverage only (design note 2026-12-18_selector_v3_inputs.md, B2 last lines
and "Snapshot and keys"): nothing here builds a feature, fits, normalises, balances or tunes on PopQA.

What the item is, verified in popqa/src/popqa/recognize/results.py:
    line 31  POOL_COLUMNS["text_id"]: "the distinct question text (the qid of its first PopQA question)"
    line 32  POOL_COLUMNS["qids"]: "every PopQA qid with this question text (select restores the text's pick to each)"
    line 39  binary rows:      "question_id": "the text id", "candidate_id": "the merge option number (also its place
             in the pool)"
    line 46  comparative rows: "question_id": "the text id"; line 47 "members": "the pool places shown (= merge option
             numbers)"; a PopQA window row has no candidate_ids column
So the contract's item_id is the text_id, a window row joins its pool by question_id == text_id, a candidate_id is the
option number, which is also its place (from 0), and the qids of a text are not keys of any row: they only restore a
text's pick to every question that shares the text. The 13,068 text ids (what the recognition ran on) and the 14,267
qids (what the scoring counts) are two different counts and are never mixed.

Worked example: text q1 holds the qids q1 and q7 and three options -> one item "q1", candidates 0, 1, 2, three
windows whose question_id is "q1"; a window with question_id "q7" is refused: q7 is a qid, not a text id.
"""

from __future__ import annotations

from shared_core.recognition.schema import WINDOW_STATUSES

from .. import contract, sources

TASK = "popqa"
PART = "transfer"                      # contract.PARTS["popqa"]: never fitted, normalised, balanced or tuned on
ITEM_ID_FIELD = "text_id"              # a pools row's key, the contract's item_id
WINDOW_ITEM_FIELD = "question_id"      # a window (and a binary) row's key: it holds the text id
QIDS_FIELD = "qids"                    # outside every key and every feature (contract.FORBIDDEN_FEATURE)


def expected_counts() -> dict:
    """``{"text_ids", "scoring_ids"}`` from the settings: the distinct question texts the recognition ran on (the
    inventory's items_on_cards of every PopQA cell) and the PopQA questions the scoring counts."""
    popqa = sources.load_config()["popqa"]
    return {"text_ids": popqa["text_ids"], "scoring_ids": popqa["scoring_ids"]}


def transfer_key(pool: dict, *, split_version: str, model: str, model_revision: str, k: int) -> dict:
    """The contract's item key of one pools row, in ITEM_KEY's order."""
    values = {"task": TASK, "split_version": split_version, "model": model, "model_revision": model_revision,
              "k": k, "item_id": pool[ITEM_ID_FIELD]}
    return {name: values[name] for name in contract.ITEM_KEY}


def candidate_ids(pool: dict) -> list[int]:
    """The candidate ids of one pools row, in pool order: the option numbers, which are the places 0 .. n-1."""
    ids = [o["option"] for o in pool["options"]]
    if ids != list(range(len(ids))):
        raise contract.ContractError(f"text {pool[ITEM_ID_FIELD]}: option numbers {ids} are not each option's place")
    return ids


def popqa_coverage(pool_rows: list[dict], window_rows: list[dict]) -> dict:
    """Counts of what a PopQA recognition run covers: texts, qids, texts that share a text with other qids, empty
    pools, options, the texts with windows (all of them, some missing, none), the windows held and expected (one per
    option) and every window status (zeros included). Refused (ContractError): a text or a (text, window) held twice,
    a qid under two texts, a text id that is not its first qid, option numbers that are not places, an option text
    held twice, a window whose question_id is not a text id of the pools (a qid is not one), a window of an empty
    pool, a window number or a member outside the pool, an unknown status."""
    pools, qid_owner = {}, {}
    for p in pool_rows:
        tid = p[ITEM_ID_FIELD]
        if tid in pools:
            raise contract.ContractError(f"text {tid} twice in the pools")
        if not p[QIDS_FIELD] or p[QIDS_FIELD][0] != tid:
            raise contract.ContractError(f"text {tid}: its id is not its first qid ({p[QIDS_FIELD][:2]})")
        for q in p[QIDS_FIELD]:
            if qid_owner.setdefault(q, tid) != tid or p[QIDS_FIELD].count(q) > 1:
                raise contract.ContractError(f"qid {q} lies under two texts ({qid_owner[q]}, {tid}) or twice in one")
        candidate_ids(p)
        texts = [o["text"] for o in p["options"]]
        if len(set(texts)) != len(texts):
            raise contract.ContractError(f"text {tid}: an option text held twice")
        pools[tid] = p
    held: dict[str, set[int]] = {}
    statuses = dict.fromkeys(WINDOW_STATUSES, 0)
    for w in window_rows:
        tid = w[WINDOW_ITEM_FIELD]
        if tid not in pools:
            raise contract.ContractError(f"a window's question_id {tid!r} is not a text id of the pools")
        n = len(pools[tid]["options"])
        if n == 0:
            raise contract.ContractError(f"text {tid}: a window of an empty pool")
        if w["window"] in held.setdefault(tid, set()):
            raise contract.ContractError(f"text {tid}: window {w['window']} twice")
        if not 0 <= w["window"] < n:
            raise contract.ContractError(f"text {tid}: window {w['window']} outside 0 .. {n - 1}")
        if any(not 0 <= m < n for m in w["members"]):
            raise contract.ContractError(f"text {tid} window {w['window']}: members {w['members']} leave the pool")
        if w["status"] not in statuses:
            raise contract.ContractError(f"text {tid} window {w['window']}: unknown status {w['status']!r}")
        held[tid].add(w["window"])
        statuses[w["status"]] += 1
    with_options = [t for t, p in pools.items() if p["options"]]
    complete = sum(1 for t in with_options if len(held.get(t, ())) == len(pools[t]["options"]))
    return {"texts": len(pools), "qids": len(qid_owner),
            "texts_with_several_qids": sum(1 for p in pools.values() if len(p[QIDS_FIELD]) > 1),
            "texts_with_empty_pool": len(pools) - len(with_options),
            "options": sum(len(p["options"]) for p in pools.values()),
            "texts_with_windows": len(held), "texts_with_every_window": complete,
            "texts_with_missing_windows": len(held) - complete,
            "texts_without_windows": len(with_options) - len(held),
            "windows": sum(len(v) for v in held.values()),
            "windows_expected": sum(len(pools[t]["options"]) for t in with_options), "statuses": statuses}


def check_full_coverage(coverage: dict) -> None:
    """Refuses a coverage that is not the whole PopQA run: other counts of texts or qids than the two pinned ones,
    or a text with options whose windows are missing."""
    counts = expected_counts()
    want = {"texts": counts["text_ids"], "qids": counts["scoring_ids"], "texts_with_missing_windows": 0,
            "texts_without_windows": 0}
    differ = {k: (coverage[k], v) for k, v in want.items() if coverage[k] != v}
    if differ:
        raise contract.ContractError(f"not the whole PopQA run (got, expected): {differ}")
