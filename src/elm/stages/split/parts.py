"""Assigning whole blocks to the parts build / tune / test, greedily per citation bin and group, so
that every (bin, group) cell meets the integer quotas of its group's fractions (``quotas``: largest
remainders, and every part with a positive fraction gets at least one paper when the cell is big
enough, so a small cell never starves tune)."""

from __future__ import annotations

import random
from collections import Counter, defaultdict

import pandas as pd

PARTS = ("build", "tune", "test")


def quotas(n: int, fractions: dict[str, float]) -> dict[str, int]:
    """``{part: papers}`` for a cell of ``n`` papers: the parts with a positive fraction, in the order
    of PARTS; a part missing or 0 in ``fractions`` is left out and never gets a paper.

    Each part gets floor(n x fraction); the papers left over go one each to the parts with the
    largest fractional parts (ties: the order of PARTS). Then, when ``n`` is at least the number of
    parts, every part gets at least one paper, taken from the part with the largest quota (ties: the
    later part in PARTS, so build keeps its papers). With {build .5, tune .1, test .4}: n=4 gives
    build 2 / tune 1 / test 1 (n x fraction would give tune 0), n=3 gives 1 / 1 / 1, n=40 gives
    20 / 4 / 16; with {tune .5, test .5}: n=1 gives tune 1 / test 0."""
    live = [p for p in PARTS if fractions.get(p, 0) > 0]
    if not live:
        return {}
    if abs(sum(fractions[p] for p in live) - 1) > 1e-6:
        raise ValueError(f"fractions must sum to 1: {fractions}")
    exact = {p: round(n * fractions[p], 9) for p in live}        # rounded: 6 x 0.1 is 0.6000000000000001
    out = {p: int(exact[p]) for p in live}
    for p in sorted(live, key=lambda p: -(exact[p] - out[p]))[:n - sum(out.values())]:   # stable: ties keep PARTS order
        out[p] += 1
    if n >= len(live):
        for p in live:
            if out[p] == 0:
                donor = max(live, key=lambda q: (out[q], PARTS.index(q)))
                out[donor] -= 1
                out[p] += 1
    return out


def assign_parts(df: pd.DataFrame, fractions: dict[str, dict[str, float]], seed: int) -> dict[str, str]:
    """``{paper_id: part}`` for a table with paper_id, citation_bin, group and block_id.

    ``fractions`` = ``{group: {part: fraction}}``; a part missing or 0 for a group is never given to
    that group. Every (bin, group) cell gets the integer ``quotas`` of its size and its group's
    fractions. Blocks are placed largest first (equal sizes in a seeded random order). A block may go
    only to a part allowed for every group in it (a block with a target and a guard paper: tune or
    test, never build). Among those it takes the part whose deficit -- quota minus papers already
    assigned, summed over the (bin, group) cells the block touches -- is largest; ties go to the first
    of build, tune, test. Singletons therefore meet the quotas exactly; a block that spans two bins or
    two groups keeps all its papers in one part."""
    quota: dict[tuple, int] = defaultdict(int)
    for (b, g), n in df.groupby(["citation_bin", "group"]).size().items():
        for p, k in quotas(int(n), fractions.get(g, {})).items():
            quota[(b, g, p)] = k
    assigned: dict[tuple, int] = defaultdict(int)
    blocks: dict[int, list[tuple[str, str, str]]] = defaultdict(list)
    for r in df.itertuples(index=False):
        blocks[int(r.block_id)].append((r.paper_id, r.citation_bin, r.group))
    order = sorted(blocks)
    random.Random(f"{seed}-blocks").shuffle(order)
    order.sort(key=lambda b: -len(blocks[b]))            # stable: equal sizes keep the shuffled order
    out: dict[str, str] = {}
    for b in order:
        groups = {g for _, _, g in blocks[b]}
        allowed = [p for p in PARTS if all(fractions.get(g, {}).get(p, 0) > 0 for g in groups)]
        if not allowed:
            raise ValueError(f"block {b} mixes groups {sorted(groups)} that share no part")
        touched = Counter((bin_, g) for _, bin_, g in blocks[b])
        best = max(allowed, key=lambda p: sum(quota[(c[0], c[1], p)] - assigned[(c[0], c[1], p)] for c in touched))
        for (bin_, g), k in touched.items():
            assigned[(bin_, g, best)] += k
        for pid, _, _ in blocks[b]:
            out[pid] = best
    return out
