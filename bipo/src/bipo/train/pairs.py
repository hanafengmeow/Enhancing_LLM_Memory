"""The pairs BiPO trains and checks on, read from a copy of a CAA-2 pairs file (caa2/data/runs/pairs/<run>/pairs.jsonl,
copied into bipo/data/inputs/ with manifest.csv: user, 2026-11-12, one pairs file for both experiments).

Two versions (user, 2026-11-12: "可以都有"), each its own vector:

| version | y+ | y- |
|---|---|---|
| verbatim | the true list as the dataset gives it (``y_plus``) | the model's greedy answer exactly as generated (``y_minus``) |
| rewritten | every true name "initial. surname" (``y_plus_rewritten``) | the answer's parsed names "initial. surname" (``y_minus_rewritten``) |

Example: y+ "R. Bagrodia; E. Deelman; Stephen Docy; T. Phan" against y- "David A. Bader; Joseph R. Crobak" (verbatim),
"R. Bagrodia; E. Deelman; S. Docy; T. Phan" against "D. Bader; J. Crobak" (rewritten).

A pair is left out, and counted by reason, when its two sides are the same text (its loss is log 2 for every vector,
it moves nothing) or when a side is empty (a refusal has no names to rewrite); everything else is refused, not skipped.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from shared_core.common.files import read_jsonl
from shared_core.common.runs import RunConfigError

VERSIONS = {"verbatim": ("y_plus", "y_minus"), "rewritten": ("y_plus_rewritten", "y_minus_rewritten")}
COLUMNS = ("paper_id", "part", "group", "x_text", "y_plus", "y_minus", "y_plus_rewritten", "y_minus_rewritten")
SAME_TEXT, EMPTY_SIDE = "same_text", "empty_side"          # the reasons a pair is left out (skip_reason)


def read_pairs(file: Path) -> list[dict]:
    """The rows of a pairs file; refused when a row lacks a column of COLUMNS or a paper has two rows."""
    rows, seen = read_jsonl(file), set()
    for r in rows:
        missing = [c for c in COLUMNS if c not in r]
        if missing:
            raise RunConfigError(f"{file}: the row of paper {r.get('paper_id')!r} lacks {missing}")
        if r["paper_id"] in seen:
            raise RunConfigError(f"{file}: paper {r['paper_id']} has two rows")
        seen.add(r["paper_id"])
    if not rows:
        raise RunConfigError(f"{file}: no pairs")
    return rows


def skip_reason(y_pos: str, y_neg: str) -> str | None:
    """Why a pair is left out (EMPTY_SIDE, SAME_TEXT), or None."""
    if not y_pos.strip() or not y_neg.strip():
        return EMPTY_SIDE
    if y_pos == y_neg:
        return SAME_TEXT
    return None


def select_pairs(rows: list[dict], groups: list[str], version: str) -> tuple[list[dict], dict[str, int]]:
    """``(pairs, skipped)``: the rows of the asked groups, in file order, as ``{paper_id, group, x, y_pos, y_neg}`` of
    the version, and the count of left-out pairs per reason. A group the file lacks and an unknown version are refused
    (a misspelling would select nothing)."""
    if version not in VERSIONS:
        raise RunConfigError(f"version must be one of {sorted(VERSIONS)}, got {version!r}")
    unknown = sorted(set(groups) - {r["group"] for r in rows})
    if unknown:
        raise RunConfigError(f"the pairs file has no group {unknown}; it has {sorted({r['group'] for r in rows})}")
    pos, neg = VERSIONS[version]
    out, skipped = [], Counter()
    for r in rows:
        if r["group"] not in groups:
            continue
        why = skip_reason(r[pos], r[neg])
        if why:
            skipped[why] += 1
            continue
        out.append({"paper_id": r["paper_id"], "group": r["group"], "x": r["x_text"], "y_pos": r[pos], "y_neg": r[neg]})
    if not out:
        raise RunConfigError(f"no pair of groups {groups} is left (left out: {dict(skipped)})")
    return out, {k: skipped.get(k, 0) for k in (SAME_TEXT, EMPTY_SIDE)}
