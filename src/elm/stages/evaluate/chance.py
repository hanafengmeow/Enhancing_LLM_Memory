"""The chance-corrected M (plan v3, section 8): how many true authors an answer names beyond what it
would match by luck. Each answer is also scored against null teams, the author lists of other papers of
the same field and citation bin (drawn with a seed, the paper itself left out); M_chance = M - the mean
M against those teams. A gain concentrated in common names shows here as no gain.
"""

from __future__ import annotations

import math
import random

from ...authorship.metrics.panel import strip_preamble
from ...authorship.metrics.recall import Scorer

POOL_KEYS = ("field", "citation_bin")


def null_pool(papers: list[dict]) -> dict[tuple, list[dict]]:
    """``{(field, bin): [papers]}`` over every paper (the pool the null teams are drawn from)."""
    pool: dict[tuple, list[dict]] = {}
    for p in papers:
        pool.setdefault(tuple(p[k] for k in POOL_KEYS), []).append(p)
    return pool


def null_teams(paper: dict, pool: dict[tuple, list[dict]], n: int, seed: int) -> list[list[str]]:
    """``n`` author lists of other papers of the paper's field and bin, chosen with the seed and the paper
    id (the same every time); fewer when the pool is small, none when the paper is alone."""
    others = [q for q in pool.get(tuple(paper[k] for k in POOL_KEYS), []) if q["paper_id"] != paper["paper_id"]]
    rnd = random.Random(f"{seed}-{paper['paper_id']}-null")
    return [list(q["authors"]) for q in (rnd.sample(others, n) if len(others) > n else others)]


def chance_corrected_m(text: str | None, m: float, teams: list[list[str]], scorer: Scorer) -> float:
    """``m`` minus the mean M of the same answer scored against each null team (NaN without teams or m)."""
    if not teams or m is None or (isinstance(m, float) and math.isnan(m)):
        return math.nan
    cleaned = strip_preamble(text)
    null = [scorer.score(team, cleaned)["m"] for team in teams]
    return float(m) - sum(null) / len(null)
