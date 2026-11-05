"""The chain question on CAA's Step 1 greedy answers: when the first name the model writes is a true author, are the
names after it true more often than when the first name is wrong? Per group, and per group and citation bin.

A later name counts as true through Step 1's counts: ``m`` (true authors matched in the whole answer) minus
``first_is_any_true`` (1 when the first name matched one). The scorer matched the first name once more, alone, for
``first_is_any_true``; in rare rows it matches the first name within the whole list but not alone, so m exceeds the later
names: those rows are counted (``n_inconsistent``) and their later true names capped at the later names' count.
"""

from __future__ import annotations

import numpy as np

from .results import ALL_BINS

MIN_NAMES = 2
RULE = (f"greedy answers with at least {MIN_NAMES} names; later true names = m - first_is_any_true, capped at the later "
        "names' count (capped rows counted as n_inconsistent); the difference of the shares with a later true name gets "
        "a percentile bootstrap interval over papers, each side resampled on its own")
LEVEL = 0.95


def later_names(row: dict) -> dict | None:
    """``{"first_true", "rest_n", "rest_true", "inconsistent"}`` of a greedy row, or None with fewer than MIN_NAMES names."""
    if row["n_names"] < MIN_NAMES:
        return None
    first, rest_n = int(row["first_is_any_true"]), row["n_names"] - 1
    rest_true = row["m"] - first
    return {"first_true": first, "rest_n": rest_n, "rest_true": min(rest_true, rest_n), "inconsistent": rest_true > rest_n}


def _side(items: list[dict]) -> tuple[int, float, float]:
    papers = len(items)
    rest_any = float(np.mean([i["rest_true"] > 0 for i in items])) if items else float("nan")
    rest_names = sum(i["rest_n"] for i in items)
    share = sum(i["rest_true"] for i in items) / rest_names if rest_names else float("nan")
    return papers, rest_any, share


def _interval(a: np.ndarray, b: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    """The percentile interval of mean(a) - mean(b) over n_boot resamples, a and b drawn on their own."""
    if a.size == 0 or b.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    diffs = [rng.choice(a, a.size).mean() - rng.choice(b, b.size).mean() for _ in range(n_boot)]
    lo, hi = np.percentile(diffs, [100 * (1 - LEVEL) / 2, 100 * (1 + LEVEL) / 2])
    return float(lo), float(hi)


def chain_row(group: str, citation_bin: str, items: list[dict], n_boot: int, seed: int) -> dict:
    """One row of greedy_chain.csv (results.CHAIN_COLUMNS) for the greedy rows ``items`` (later_names of each)."""
    true_side = [i for i in items if i["first_true"]]
    wrong_side = [i for i in items if not i["first_true"]]
    p_t, any_t, share_t = _side(true_side)
    p_w, any_w, share_w = _side(wrong_side)
    lo, hi = _interval(np.array([i["rest_true"] > 0 for i in true_side], dtype=float),
                       np.array([i["rest_true"] > 0 for i in wrong_side], dtype=float), n_boot, seed)
    return {"group": group, "citation_bin": citation_bin, "papers_first_true": p_t, "papers_first_wrong": p_w,
            "rest_any_first_true": any_t, "rest_any_first_wrong": any_w, "rest_names_share_first_true": share_t,
            "rest_names_share_first_wrong": share_w, "diff_rest_any": any_t - any_w, "diff_ci_low": lo, "diff_ci_high": hi,
            "n_inconsistent": sum(i["inconsistent"] for i in items)}


def chain_tables(greedy: dict[str, dict], labels: dict[str, dict], n_boot: int, seed: int) -> tuple[list[dict], list[dict]]:
    """(rows per group, rows per group and citation bin), groups and bins in sorted order; ``greedy`` and ``labels``
    by paper id (every greedy paper labelled)."""
    items: dict[tuple[str, str], list[dict]] = {}
    for pid, row in greedy.items():
        later = later_names(row)
        if later is not None:
            lab = labels[pid]
            items.setdefault((lab["group"], lab["citation_bin"]), []).append(later)
    groups = sorted({g for g, _ in items})
    per_group = [chain_row(g, ALL_BINS, [i for (gg, _), v in items.items() if gg == g for i in v], n_boot, seed) for g in groups]
    per_bin = [chain_row(g, b, items[(g, b)], n_boot, seed) for g, b in sorted(items)]
    return per_group, per_bin
