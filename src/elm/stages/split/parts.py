"""Assigning whole blocks to the parts build / tune / test, greedily per citation bin and group, so
that every (bin, group) cell approaches the fractions of its group."""

from __future__ import annotations

import random
from collections import Counter, defaultdict

import pandas as pd

PARTS = ("build", "tune", "test")


def assign_parts(df: pd.DataFrame, fractions: dict[str, dict[str, float]], seed: int) -> dict[str, str]:
    """``{paper_id: part}`` for a table with paper_id, citation_bin, group and block_id.

    ``fractions`` = ``{group: {part: fraction}}``; a part missing or 0 for a group is never given to
    that group. Blocks are placed largest first (equal sizes in a seeded random order). A block may go
    only to a part allowed for every group in it (a block with a target and a guard paper: tune or
    test, never build). Among those it takes the part whose deficit -- expected papers (cell size x
    fraction) minus papers already assigned, summed over the (bin, group) cells the block touches --
    is largest; ties go to the first of build, tune, test. Singletons therefore fill the fractions
    almost exactly; a block that spans two bins or two groups keeps all its papers in one part."""
    expected: dict[tuple, float] = {}
    for (b, g), n in df.groupby(["citation_bin", "group"]).size().items():
        for p in PARTS:
            expected[(b, g, p)] = n * fractions.get(g, {}).get(p, 0)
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
        best = max(allowed, key=lambda p: sum(expected[(c[0], c[1], p)] - assigned[(c[0], c[1], p)] for c in touched))
        for (bin_, g), k in touched.items():
            assigned[(bin_, g, best)] += k
        for pid, _, _ in blocks[b]:
            out[pid] = best
    return out
