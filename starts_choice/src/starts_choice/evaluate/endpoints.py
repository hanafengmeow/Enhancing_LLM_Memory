"""The read of one paper against its true authors (evaluator side only): the panel of an answer, the answer a selector
returns from a pool, what a pool reaches, and the donor null.

    returned answer  the answer a selector returns from a pool against the stored greedy answer: true authors named
                     (M; strict M = matches at levels L1-L3), made-up names (H), names written, recall = M / (M + U),
                     jaccard = M / (M + U + H) (docs/decisions.md 2026-11-18: 1 - HR2 is called Jaccard, recall is
                     M / (M + U) only)
    pool             the true authors named anywhere in a pool (coverage), its tokens, its distinct answers
    donor null       how many true authors of OTHER papers the same pool "names" (same field and citation bin, another
                     author block): what a pool reaches by writing many common names

Ported from experimental/routes/endpoints.py (``matched``, ``pool_true``, ``donors_of``, ``donor_null``, ``selected``
unchanged in what they compute, but for a true list that holds the same string twice: ``copies``) and
experimental/scripts/conditioned/read.py (``with_rates``). Left out: construction, novelty against 100 history samples,
the displayed-option coverage and the donor null's sensitivity row.
"""

from __future__ import annotations

import random
from collections import Counter

from shared_core.authorship.metrics.panel import STRICT_THRESHOLD, answer_matches
from shared_core.stats.rescues import rescued_lost

from ..answer.results import CHOICE, SELECTORS
from .results import BANDS, METRICS


def band_of(citation_bin: str) -> str:
    """The citation band of a citation bin (BANDS); an unknown bin is refused, never put into a band silently."""
    for band, bins in BANDS.items():
        if citation_bin in bins:
            return band
    raise ValueError(f"unknown citation bin {citation_bin!r}")


class Matches:
    """``matched`` with a memory: nested pools share candidates and a pool repeats texts, so each (true list, text,
    finish reason) is matched once. One instance per paper (its memory is dropped with it)."""

    def __init__(self):
        self.seen = {}

    def __call__(self, authors: list[str], text: str, finish_reason=None) -> dict:
        key = (tuple(authors), text, finish_reason)
        if key not in self.seen:
            self.seen[key] = matched(authors, text, finish_reason)
        return self.seen[key]


def copies(names: list[str]) -> set[tuple[str, int]]:
    """Each name with the number of its copy, so that a name written twice stays two members of a set: ["Wei Wang",
    "Bo Li", "Wei Wang"] -> {("Wei Wang", 0), ("Bo Li", 0), ("Wei Wang", 1)}. A true list may hold the same string twice
    (40 of split v3's 3,829 test papers), and each copy is one true author, as in the panel's M. The sets' union over a
    pool keeps the most copies any one answer names; their difference is the copies one answer names beyond another."""
    seen = Counter()
    out = set()
    for name in names:
        out.add((name, seen[name]))
        seen[name] += 1
    return out


def matched(authors: list[str], text: str, finish_reason=None) -> dict:
    """The true authors a text names (all levels, and L1-L3 only; each a (true author, copy) pair of ``copies``), its
    made-up names, the true authors it leaves out and its names. The true authors named and left out add up to the true
    list; anything else is refused (a set of author strings counted a duplicated true author once: Gemini audit SC-1,
    2026-11-30)."""
    m = answer_matches(authors, text, finish_reason)
    true = copies([t for _, t in m["pairs"]])
    strict = copies([t for (_, t), lvl in zip(m["pairs"], m["levels"]) if lvl <= STRICT_THRESHOLD])
    if len(true) + len(m["unretrieved"]) != len(authors):
        raise ValueError(f"{len(authors)} true authors, but {len(true)} named and {len(m['unretrieved'])} left out: "
                         f"{authors!r}")
    return {"true": true, "strict": strict, "h": len(m["hallucinated"]), "u": len(m["unretrieved"]),
            "names": len(m["names"])}


def panel_of(m: dict) -> dict:
    """METRICS of one matched answer: M (true authors named, one per copy in the true list), strict M, H, names,
    recall = M / (M + U) and jaccard = M / (M + U + H). A paper with no true author is refused, not scored 0.

    Worked example: 4 true authors, the answer names 1 of them and 2 made-up names: M 1, U 3, H 2; recall 1/4 = 0.25,
    jaccard 1/6 = 0.167. Without the 2 made-up names recall stays 0.25 and jaccard rises to 0.25."""
    g = len(m["true"]) + m["u"]
    if g == 0:
        raise ValueError("a paper with no true author")
    return {"m": len(m["true"]), "m_strict": len(m["strict"]), "h": m["h"], "names": m["names"],
            "recall": len(m["true"]) / g, "jaccard": len(m["true"]) / (g + m["h"])}


def pool_true(score, authors: list[str], candidates: list[dict]) -> tuple[set, set]:
    """The true authors named anywhere in a pool: all levels, and L1-L3 only."""
    true, strict = set(), set()
    for c in candidates:
        m = score(authors, c["text"], c["finish_reason"])
        true |= m["true"]
        strict |= m["strict"]
    return true, strict


def donors_of(paper: dict, same_stratum: list[dict], n: int, seed: int) -> list[dict]:
    """Up to ``n`` other papers of ``same_stratum`` (the papers of the paper's field and citation bin) whose author
    block is not the paper's, drawn with a seed per paper (the routes read's main donors: its seed text is kept)."""
    cand = sorted((d for d in same_stratum if d["paper_id"] != paper["paper_id"] and d["block_id"] != paper["block_id"]),
                  key=lambda d: d["paper_id"])
    return random.Random(f"{seed}-{paper['paper_id']}-True").sample(cand, min(n, len(cand)))


def donor_null(score, candidates: list[dict], donors: list[dict]) -> dict:
    """The mean, over donors, of the donor's true authors the pool names, and the share of donors with any."""
    if not donors:
        return {"donors": 0, "donor_true": float("nan"), "donor_any": float("nan")}
    hits = [len(pool_true(score, d["gold"]["authors"], candidates)[0]) for d in donors]
    return {"donors": len(donors), "donor_true": sum(hits) / len(hits), "donor_any": sum(h > 0 for h in hits) / len(hits)}


def selected(answers: list[dict], choice: dict | None, selector: str) -> dict | None:
    """The distinct answer a selector returns from a pool (ties: first written), or None for an empty pool."""
    if not answers:
        return None
    if selector == CHOICE:
        if choice is None:        # asked, but only one option could be shown: the most written answer (choice_items' first)
            return min(answers, key=lambda a: (-a["count"], a["answer"]))
        return answers[choice["answer_index"][choice["chosen"]]]
    key = {"count": lambda a: a["count"], "forward_sum": lambda a: a["forward_sum"],
           "forward_mean": lambda a: a["forward_mean"]}[selector]
    return max(answers, key=lambda a: (key(a), -a["answer"]))


def pool_row(score, paper: dict, arm: str, k: int, candidates: list[dict], answers: list[dict], donors: list[dict]) -> dict:
    """One pool of one paper (results.POOL_COLUMNS): what it reaches, what it cost, the donor null."""
    true, strict = pool_true(score, paper["gold"]["authors"], candidates)
    return {"paper_id": paper["paper_id"], "group": paper["group"], "citation_bin": paper["citation_bin"],
            "band": band_of(paper["citation_bin"]), "block_id": paper["block_id"], "arm": arm, "k": k,
            "pool_true": len(true), "pool_strict": len(strict), "covered": int(bool(true)), "covered_strict": int(bool(strict)),
            "tokens": sum(c["prompt_tokens"] + c["new_tokens"] for c in candidates) + candidates[0]["overhead_tokens"],
            "distinct": len(answers), **donor_null(score, candidates, donors)}


def paper_rows(score, paper: dict, arm: str, k: int, answers: list[dict], choice: dict | None, choice_asked: bool) -> list[dict]:
    """One row per selector for one pool of one paper (results.PAPER_COLUMNS): the panel of the stored greedy answer
    (the reference) and of the answer the selector returns (an empty pool returns the empty answer), their difference,
    and the true authors recovered and lost. A pool the answer step asked no choice question about gets no choice row:
    an unasked question is never recorded as a choice."""
    gold = paper["gold"]["authors"]
    g = score(gold, paper["greedy_text"], paper["greedy_finish"])
    ref = panel_of(g)
    rows = []
    for sel in SELECTORS:
        if sel == CHOICE and not choice_asked:
            continue
        a = selected(answers, choice, sel)
        m = score(gold, a["text"], a["finish_reason"]) if a else score(gold, "", None)
        got = panel_of(m)
        rows.append({"paper_id": paper["paper_id"], "group": paper["group"], "citation_bin": paper["citation_bin"],
                     "band": band_of(paper["citation_bin"]), "block_id": paper["block_id"], "arm": arm, "k": k,
                     "selector": sel, "answer": a["answer"] if a else None,
                     **{f"ref_{x}": ref[x] for x in METRICS}, **got, **{f"d_{x}": got[x] - ref[x] for x in METRICS},
                     "recovered_ids": len(m["true"] - g["true"]), "lost_ids": len(g["true"] - m["true"]),
                     "recovered_names": "; ".join(t for t, _ in sorted(m["true"] - g["true"])),
                     "lost_names": "; ".join(t for t, _ in sorted(g["true"] - m["true"]))})
    rescued, lost = rescued_lost([r["ref_m"] for r in rows], [r["m"] for r in rows])
    for r, a, b in zip(rows, rescued, lost):
        r.update(rescued=int(a), lost=int(b))
    return rows
