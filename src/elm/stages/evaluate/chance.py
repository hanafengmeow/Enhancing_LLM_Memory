"""The chance-corrected M (plan v3, section 8): how many true authors an answer names beyond what it
would match by luck. Each answer is also scored against null teams, the author lists of other papers
with the same number of authors as the true list and, when enough exist, of the same field and
citation bin (drawn with a seed, the paper itself left out); M_chance = M - the mean M against those
teams. A gain concentrated in common names shows here as no gain.

The size is the hard constraint (a team of 2 scored against teams of 8 would match by luck far more
often); the field and the bin are preferred step by step: same field and bin, then same field, then
any paper of that size. "A similar mix of names" (section 8) is not implemented: there is no measure of
name commonness in the project (it would need a name-frequency list of the field), and the field + bin
+ size match is the part of it the data carry (the evaluate README says so).
"""

from __future__ import annotations

import math
import random

from ...authorship.metrics.panel import answer_names
from ...authorship.metrics.recall import Scorer

POOL_KEYS = ("field", "citation_bin")


def null_pool(papers: list[dict]) -> dict[int, list[dict]]:
    """``{team size: [papers]}`` over every paper (the pool the null teams are drawn from)."""
    pool: dict[int, list[dict]] = {}
    for p in papers:
        pool.setdefault(len(p["authors"]), []).append(p)
    return pool


def null_teams(paper: dict, pool: dict[int, list[dict]], n: int, seed: int) -> list[list[str]]:
    """``n`` author lists of other papers with the paper's team size, chosen with the seed and the paper
    id (the same every time): from its field and bin when at least ``n`` such papers exist, else those
    plus the rest of its field, else plus any paper of that size; fewer when the size is rare, none
    when the paper is alone."""
    size = len(paper["authors"])
    others = [q for q in pool.get(size, []) if q["paper_id"] != paper["paper_id"]]
    tiers = [[q for q in others if all(q[k] == paper[k] for k in POOL_KEYS)],
             [q for q in others if q["field"] == paper["field"]],
             others]
    rnd = random.Random(f"{seed}-{paper['paper_id']}-null")
    chosen: list[dict] = []
    for tier in tiers:
        rest = [q for q in tier if q not in chosen]
        need = n - len(chosen)
        chosen += rnd.sample(rest, need) if len(rest) > need else rest
        if len(chosen) >= n:
            break
    return [list(q["authors"]) for q in chosen]


def chance_corrected_m(text: str | None, m: float, teams: list[list[str]], scorer: Scorer,
                       finish_reason: str | None = None) -> float:
    """``m`` minus the mean M of the same answer scored against each null team (NaN without teams or m). The answer
    is cleaned exactly as the panel cleans it for ``m`` (panel.answer_names: preamble, "et al.", the half-written
    last name of a cut-off answer), so both numbers count the same names."""
    if not teams or m is None or (isinstance(m, float) and math.isnan(m)):
        return math.nan
    cleaned = "; ".join(answer_names(text, finish_reason))
    null = [scorer.score(team, cleaned)["m"] for team in teams]
    return float(m) - sum(null) / len(null)
