"""The read of a routes run against the true authors (evaluator side only; scripts/routes/read.py writes the tables).
The three endpoints of the joint recommendation of 2026-11-17, kept apart:

    primary        the answer a selector returns from a pool, against the greedy answer, per paper: true authors named
                   (M; strict M = matches at levels L1-L3), made-up names (H), names written
    construction   true authors a pool reaches that its reference pool does not (starts and cues: the ordinary pool of
                   the same size; ordinary: the greedy answer)
    novelty        true authors a pool reaches that none of the paper's 100 stored samples named (a diagnostic)

and beside them the donor null: how many true authors of other papers the same pool "reaches" (same field and citation
bin; main: author block disjoint from the paper, an evaluator-side control built from labels; sensitivity: the block
not checked). Raw rates, the donor null and their contrast are reported apart, never as labels of single names.
"""

from __future__ import annotations

import random

from shared_core.authorship.metrics.panel import answer_matches, copies
from shared_core.authorship.names import ET_AL

from .choice import option_names

STRICT_LEVEL = 3
SELECTORS = ("count", "forward_sum", "forward_mean", "choice")


def matched(authors: list[str], text: str, finish_reason=None) -> dict:
    """The true authors a text names (all levels, and L1-L3 only; each a (true author, copy) pair of the panel's
    ``copies``, so that a true list holding the same string twice counts each copy), its made-up names and its names."""
    m = answer_matches(authors, text, finish_reason)
    true = set(copies(t for _, t in m["pairs"]))
    strict = set(copies(t for (_, t), lvl in zip(m["pairs"], m["levels"]) if lvl <= STRICT_LEVEL))
    return {"true": true, "strict": strict, "h": len(m["hallucinated"]), "names": len(m["names"])}


def pool_true(authors: list[str], candidates: list[dict]) -> tuple[set, set]:
    true, strict = set(), set()
    for c in candidates:
        m = matched(authors, c["text"], c["finish_reason"])
        true |= m["true"]
        strict |= m["strict"]
    return true, strict


def donors_of(paper: dict, pool: list[dict], n: int, seed: int, block_disjoint: bool) -> list[dict]:
    """Up to ``n`` other papers of the same field and citation bin (author block disjoint when asked), drawn with a
    seed per paper."""
    cand = sorted((d for d in pool if d["paper_id"] != paper["paper_id"] and d["field"] == paper["field"]
                   and d["citation_bin"] == paper["citation_bin"]
                   and (not block_disjoint or d["block_id"] != paper["block_id"])), key=lambda d: d["paper_id"])
    return random.Random(f"{seed}-{paper['paper_id']}-{block_disjoint}").sample(cand, min(n, len(cand)))


def donor_null(candidates: list[dict], donors: list[dict]) -> dict:
    """The mean, over donors, of the donor's true authors the pool names, and the share of donors with any."""
    if not donors:
        return {"donors": 0, "donor_true": float("nan"), "donor_any": float("nan")}
    hits = [len(pool_true(d["authors"], candidates)[0]) for d in donors]
    return {"donors": len(donors), "donor_true": sum(hits) / len(hits), "donor_any": sum(h > 0 for h in hits) / len(hits)}


def selected(answers: list[dict], choice: dict | None, selector: str) -> dict | None:
    """The distinct answer a selector returns from a pool (ties: first written), or None for an empty pool."""
    if not answers:
        return None
    if selector == "choice":
        if choice is None:        # asked, but only one option could be shown: the most written answer (choice_items' first)
            return min(answers, key=lambda a: (-a["count"], a["answer"]))
        return answers[choice["answer_index"][choice["chosen"]]]
    key = {"count": lambda a: a["count"], "forward_sum": lambda a: a["forward_sum"],
           "forward_mean": lambda a: a["forward_mean"]}[selector]
    return max(answers, key=lambda a: (key(a), -a["answer"]))


def visible_covered(gold: list[str], answers: list[dict], choice: dict | None) -> int:
    """Whether the options the choice question showed name a true author: each shown option is the answer's first
    names, capped with "et al." (choice.option_names), so a true author written ninth is not shown (Codex, 2026-11-17).
    Without a choice question (one distinct answer) the one answer's shown names count."""
    shown = [answers[i] for i in choice["answer_index"]] if choice else answers[:1]
    return int(any(matched(gold, "; ".join(n for n in option_names(a["text"], a["finish_reason"]) if n != ET_AL))["true"]
                   for a in shown))


def paper_rows(paper: dict, cands: dict, answers: dict, choices: dict, donor_pool: list[dict], n_donors: int, seed: int,
               choice_asked: dict | None = None) -> list[dict]:
    """One row per arm and selector of one paper (``cands``/``answers``: {arm: rows}; ``choices``: {arm: row}). A pool
    the run asked no choice question about (``choice_asked[arm]`` False: its size is not in choice_ks) gets no choice
    row and no displayed-option coverage: an unasked question is never recorded as a choice (Codex, 2026-11-17)."""
    choice_asked = choice_asked or {}
    gold = paper["gold"]["authors"]
    g = matched(gold, paper["greedy_text"], paper["greedy_finish"])
    hist_true, _ = pool_true(gold, paper["evaluation"]["history_samples"])          # the union over the 100 samples
    reach = {arm: pool_true(gold, cands[arm]) for arm in cands}
    main_d = donors_of(paper, donor_pool, n_donors, seed, True)
    sens_d = donors_of(paper, donor_pool, n_donors, seed, False)
    rows = []
    for arm in cands:
        true, strict = reach[arm]
        suffix = arm[arm.index("@"):] if "@" in arm else ""            # "starts@16" is compared with "ordinary@16"
        ref = g["true"] if arm.startswith("ordinary") else reach.get(f"ordinary{suffix}", (set(),))[0]
        d_main, d_sens = donor_null(cands[arm], main_d), donor_null(cands[arm], sens_d)
        base = {"paper_id": paper["paper_id"], "citation_bin": paper["citation_bin"], "block_id": paper["block_id"], "arm": arm,
                "pool_true": len(true), "pool_strict": len(strict), "covered": int(bool(true)), "covered_strict": int(bool(strict)),
                "construction": len(true - ref), "novel": len(true - hist_true), "history_true": len(hist_true),
                "tokens": sum(c["prompt_tokens"] + c["new_tokens"] for c in cands[arm]) + cands[arm][0]["overhead_tokens"],
                "distinct": len(answers[arm]), "donor_true": d_main["donor_true"], "donor_any": d_main["donor_any"],
                "donors": d_main["donors"], "donor_true_sens": d_sens["donor_true"], "donor_any_sens": d_sens["donor_any"],
                "greedy_m": len(g["true"]), "greedy_m_strict": len(g["strict"]), "greedy_h": g["h"], "greedy_names": g["names"],
                "visible_covered": (visible_covered(gold, answers[arm], choices.get(arm)) if choice_asked.get(arm, True)
                                    else None),
                "share_answers_with_true": (sum(bool(matched(gold, a["text"], a["finish_reason"])["true"]) for a in answers[arm])
                                            / len(answers[arm]) if answers[arm] else float("nan"))}
        for sel in SELECTORS:
            if sel == "choice" and not choice_asked.get(arm, True):
                continue
            a = selected(answers[arm], choices.get(arm), sel)
            m = matched(gold, a["text"], a["finish_reason"]) if a else {"true": set(), "strict": set(), "h": 0, "names": 0}
            rows.append({**base, "selector": sel, "m": len(m["true"]), "m_strict": len(m["strict"]), "h": m["h"],
                         "names": m["names"], "d_m": len(m["true"]) - len(g["true"]), "d_m_strict": len(m["strict"]) - len(g["strict"]),
                         "d_h": m["h"] - g["h"], "d_names": m["names"] - g["names"],
                         "recovered": len(m["true"] - g["true"]), "lost_ids": len(g["true"] - m["true"])})
    return rows
