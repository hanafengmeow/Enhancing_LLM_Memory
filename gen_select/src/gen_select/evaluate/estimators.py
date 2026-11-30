"""One paper's n sampled answers turned into the three paper-level values of Step 4, each with the METRICS of
scoring.py (gen_select/docs/designdoc.md, Step 4):

- ``answer`` (a), the mean over the paper's n answers of each answer's metric: what one sampled answer looks like at
  this temperature. It does not depend on k; HR4 averages the answers that name somebody (NaN when none does).
- ``pooled`` (b) at k: the k answers' names as one deduplicated list. Its people are the distinct people the k answers
  wrote, grouped by rule A of Step 2 (shared_core.authorship.people) over these k answers only, in the order taken (a spelling joins
  the first person whose first spelling the prior matcher matches at level 1-4), so an answer outside the k never
  changes who is one person; M = the true authors named by at least one of them (the union of their ``matched``); U = true
  authors - M; H = its people none of whose spellings in the k answers matched a true author; n_names = its people;
  the rates from these counts. At k = 1 it is one answer with its repeated people counted once.
- ``best`` (c) at k: the one answer among the k with the most true authors (M), a tie to the fewest made-up names (H),
  then to the earliest; all its metrics as the panel scored it. An upper bound: choosing it needs the answer key.

k answers drawn from n: (b) and (c) at k are averaged over ``n_orders`` orders of the n answers (order 0 = sample
order, the others random permutations seeded by the paper), each order taking its first k. Every order is a draw
of k answers without replacement, so the average estimates the expected value over all draws of k from these n
answers, not the value of whichever k came first. At k = n every order takes the same answers, so M is the same in
every order, but the pooled people (H, n_names, HR2, HR4) may differ, since rule A depends on the order (code-review,
2026-11-02: 11 of 40 T=1.0 papers). Why orders rather than
the closed forms (1 - C(n - c, k) / C(n, k) for "named at least once"): one method serves every metric, the
ratios (HR2 of the pooled list) and the best answer included, and order 0 alone reproduces "the first k".

Worked example (true authors A, B; three answers: "A; X", "B; X", "Y"; X a made-up person): (a) M = (1 + 1 + 0) / 3;
(b) at k = 2 in sample order: people {A, X, B}, M 2, H 1, U 0, HR2 1/3; (c) at k = 2 in sample order: "A; X" (M 1,
H 1, the earlier of the tie), HR2 2/3.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter

import numpy as np

from ..group.results import assign_people
from .scoring import METRICS, rates

ANSWER, POOLED, BEST = "answer", "pooled", "best"
WAYS = (ANSWER, POOLED, BEST)
ORDER_RULE = ("pooled and best at k: averaged over n_orders orders of the paper's n answers (order 0 = sample order, the "
              "others random permutations seeded by seed and the paper id), each taking its first k")
POOL_RULE = ("pooled list of k answers: people = distinct people written (rule A over these k answers only, in the order "
             "taken); M = true authors named by at least one answer; U = true authors - M; H = people none of whose "
             "spellings in the k answers matched a true author; n_names = people")
BEST_RULE = ("best of k answers, the maximum-M oracle: the most true authors (M), a tie to the fewest made-up names (H), "
             "then the earliest")


def paper_orders(n: int, n_orders: int, seed: int, paper_id: str) -> list[list[int]]:
    """``n_orders`` orders of ``range(n)``: the sample order first, then random permutations from a generator seeded by
    ``seed`` and the paper id (sha256), so a paper gets the same orders in any process and any run order."""
    digest = hashlib.sha256(f"{seed}|{paper_id}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    return [list(range(n))] + [rng.permutation(n).tolist() for _ in range(n_orders - 1)]


def answer_means(scored: list[dict]) -> dict:
    """(a): each metric's mean over the answers, NaN values (HR4 of an answer with no name) left out."""
    return {k: _nanmean([s[k] for s in scored]) for k in METRICS}


def _nanmean(values) -> float:
    x = [v for v in values if not (isinstance(v, float) and math.isnan(v))]
    return sum(x) / len(x) if x else math.nan


def _walk(true_authors: list[str], scored: list[dict], order: list[int], ks: set[int]) -> dict:
    """``{(way, k): metrics}`` of (b) and (c) for the first k answers of ``order``, for every k in ``ks``, in one pass:
    the pooled list grows answer by answer (module docstring); the best answer is the first with the most M, then the
    fewest H (a later answer replaces it only when strictly better). People: rule A over the spellings in this order;
    a spelling's person depends only on the spellings before it, so the first k answers' people are exactly rule A
    over those k answers alone."""
    spellings = list(dict.fromkeys(n for i in order for n in scored[i]["names"]))
    person_of = dict(zip(spellings, assign_people(spellings)))
    matched: Counter = Counter()
    people, true_people, best, out = set(), set(), None, {}
    for j, i in enumerate(order, start=1):
        s = scored[i]
        matched |= s["matched"]
        people |= {person_of[n] for n in s["names"]}
        true_people |= {person_of[n] for n in s["matched_names"]}
        if best is None or (s["m"], -s["h"]) > (best["m"], -best["h"]):
            best = s
        if j in ks:
            m = sum(matched.values())
            out[(POOLED, j)] = rates(len(people), m, len(people - true_people), len(true_authors) - m)
            out[(BEST, j)] = {k: best[k] for k in METRICS}
    return out


def paper_values(true_authors: list[str], scored: list[dict], ks: list[int], orders: list[list[int]]) -> dict:
    """``{(way, k): {metric: value}}`` for one paper: (a) under k = None; (b) and (c) at every k of ``ks`` up to the
    paper's number of answers, each the mean over ``orders`` (HR4's NaN, a list with no name, left out)."""
    out = {(ANSWER, None): answer_means(scored)}
    walks = [_walk(true_authors, scored, order, set(ks)) for order in orders]
    for key in walks[0]:
        out[key] = {m: _nanmean([w[key][m] for w in walks]) for m in METRICS}
    return out
