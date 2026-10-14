"""Blocks: papers whose authors share a key stay in one part of the split, so the same person never
sits in build and in test. Key = surname + first initial + field ("wang_y|biology"; plan_v3.md
section 3, decided by the user on 2026-10-14). The leakage check uses the key without the field."""

from __future__ import annotations

import math

from unidecode import unidecode

KEY_NAME = "surname_initial_field"


def name_key(name: str) -> str:
    """``"Yan Wang"``, ``"Y. Wang"`` -> ``"wang_y"``: the last word is the surname, the first letter of the
    first word the initial; accents are folded and punctuation dropped the way the grading matcher
    does it (``"Garcia-Tasende"`` -> ``garciatasende``). A one-word name gives ``"wang_"``."""
    words = "".join(c for c in unidecode(name) if c.isalpha() or c.isspace()).lower().split()
    if not words:
        return ""
    return f"{words[-1]}_{words[0][0] if len(words) > 1 else ''}"


def author_keys(authors: list[str], field: str | None) -> set[str]:
    """The keys of a paper's authors, scoped to its field (``"wang_y|biology"``); ``field=None`` leaves
    the field out (the leakage check)."""
    keys = {k for k in map(name_key, authors) if k}
    return {f"{k}|{field}" for k in keys} if field is not None else keys


def find_blocks(keys_of: dict[str, set[str]]) -> dict[str, int]:
    """``{paper_id: block_id}``: the connected components of "share a key" (a paper with several authors
    links all of them). Blocks are numbered from 0 by size, largest first, ties by the smallest paper
    id, so the same papers always give the same ids."""
    parent: dict[str, str] = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    first_paper: dict[str, str] = {}
    for pid in sorted(keys_of):
        find(pid)
        for k in keys_of[pid]:
            if k in first_paper:
                union(pid, first_paper[k])
            else:
                first_paper[k] = pid
    members: dict[str, list[str]] = {}
    for pid in keys_of:
        members.setdefault(find(pid), []).append(pid)
    blocks = sorted(members.values(), key=lambda ids: (-len(ids), min(ids)))
    return {pid: i for i, ids in enumerate(blocks) for pid in ids}


def leakage_share(part_of: dict[str, str], keys_of: dict[str, set[str]], source: str = "build",
                  target: str = "test") -> float:
    """The share of ``target`` papers that share a key (surname + initial, any field when ``keys_of``
    was built without the field) with a ``source`` paper. NaN without target papers."""
    source_keys = set().union(*(keys_of[p] for p, part in part_of.items() if part == source)) if part_of else set()
    targets = [p for p, part in part_of.items() if part == target]
    if not targets:
        return math.nan
    return sum(bool(keys_of[p] & source_keys) for p in targets) / len(targets)
