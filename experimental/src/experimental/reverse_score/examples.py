"""The examples a reverse_score run scores, and the checks around the scoring: one example per paper, side (gold, greedy)
and title (the paper's own, then its control titles); what the chosen control titles look like; and whether the scorer
returned every example once with finite per-token scores."""

from __future__ import annotations

import math

from shared_core.common.runs import RunConfigError

SIDES = ("gold", "greedy")


def control_report(rows: list[dict], controls: dict, pool: list[dict], count: int) -> dict:
    """What the chosen control titles look like: how many papers got ``count`` of them, fewer, or none, and how many
    control titles share the paper's author block (a paper of the same block may share an author: the read can leave
    those out). Refused: a control that is the paper itself or is not in the pool."""
    by_id = {p["paper_id"]: p for p in pool}
    n_controls, same_block = {}, {}
    for r in rows:
        ids = controls.get(r["paper_id"], [])
        bad = [c for c in ids if c == r["paper_id"] or c not in by_id]
        if bad or len(set(ids)) != len(ids):
            raise RunConfigError(f"control titles of paper {r['paper_id']}: itself, unknown or repeated ({ids})")
        n_controls[r["paper_id"]] = len(ids)
        same_block[r["paper_id"]] = sum(by_id[c]["block_id"] == r["block_id"] for c in ids)
    return {"asked": count, "papers_with_all": sum(n == count for n in n_controls.values()),
            "papers_with_fewer": sum(0 < n < count for n in n_controls.values()),
            "papers_with_none": sum(n == 0 for n in n_controls.values()),
            "control_titles": sum(n_controls.values()), "control_titles_of_the_same_block": sum(same_block.values())}


def build_examples(rows: list[dict], controls: dict, pool: list[dict]) -> list[dict]:
    """One example per paper, side and title: the paper's own title first, then its control titles."""
    by_id = {p["paper_id"]: p for p in pool}
    out = []
    for r in rows:
        titles = [(r["paper_id"], r["title"], True)] + [(c, by_id[c]["title"], False) for c in controls.get(r["paper_id"], [])]
        for side in SIDES:
            out += [{"example_id": f"{r['paper_id']}|{side}|{tid}", "paper_id": r["paper_id"], "side": side,
                     "candidate_text": r[side], "title_id": tid, "title": title, "own_title": own,
                     "same_block": by_id[tid]["block_id"] == r["block_id"] if not own else True}
                    for tid, title, own in titles]
    return out


def check_scored(examples: list[dict], scored: list[dict], logps_key: str = "title_logps") -> None:
    """Every example came back once, with its per-token log probabilities (``logps_key``: the title's in the reverse
    pass, the answer's in the forward pass), all finite."""
    if [s.get("example_id") for s in scored] != [e["example_id"] for e in examples]:
        raise RunConfigError(f"scoring returned {len(scored)} rows for {len(examples)} examples, or another order")
    for s in scored:
        lp = s.get(logps_key)
        if not lp or s.get("n_tokens") != len(lp) or not all(isinstance(x, float) and math.isfinite(x) for x in lp):
            raise RunConfigError(f"example {s['example_id']}: no finite per-token score")
        if not math.isclose(s["sum_logp"], sum(lp), rel_tol=1e-4, abs_tol=1e-3):
            raise RunConfigError(f"example {s['example_id']}: sum_logp {s['sum_logp']} is not the sum of its tokens {sum(lp)}")
