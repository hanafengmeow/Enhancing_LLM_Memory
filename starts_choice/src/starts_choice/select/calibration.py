"""The threshold fit of the select step (docs/discussions/codex/design/2026-12-16_name_selection_ab.md 7.1), on the tune
part only. Pure: no file, no gold answer; a paper's M and H come from the ``outcome`` the caller passes.

    block_folds   the tune papers cut into folds by author block, seeded: a block is never split
    paper_curve   one paper's selections at every threshold (shared_core.recognition.selection.threshold, B's vote rule
                  included), each with its true names M and made-up names H; the first row is "select nobody"
    outcome_at    the row in force at a tau (None: select nobody)
    fit_tau       the tau that maximises the summed M subject to the summed H <= the summed greedy H; ties go to the
                  smaller H, then the higher tau (select nobody counts as the highest); the candidates are the distinct
                  scores of the papers given, plus select nobody
    calibrate     per fold the fit on the other folds (the held-out papers' out-of-fold tau), then the refit on all

Worked example (tests/select/test_calibration.py): a (scores 0.9, 0.5, 0.2) and b (0.7, 0.3), greedy H 1 and 0: tau
0.9 gives M 1 H 0, tau 0.7 M 1 H 1, every lower tau H 2 or more; the fit is 0.9.
"""

from __future__ import annotations

import random
from collections import Counter
from typing import Callable

from shared_core.recognition.selection import threshold

NOBODY = None                              # the tau that selects nobody


def block_folds(blocks: dict[str, object], n_folds: int, seed: int) -> dict[str, int]:
    """Paper -> fold (0 .. n_folds - 1). The blocks are shuffled by ``seed`` (in the sorted order of their ids, so the
    order the papers come in does not matter), then dealt the largest first, each to the fold with the fewest papers
    so far (the lowest fold on a tie). Refused (ValueError): fewer than 2 folds, fewer blocks than folds."""
    if isinstance(n_folds, bool) or not isinstance(n_folds, int) or n_folds < 2:
        raise ValueError(f"at least 2 folds are needed, not {n_folds!r}")
    sizes = Counter(blocks.values())
    ids = sorted(sizes, key=lambda b: (type(b).__name__, b))
    if len(ids) < n_folds:
        raise ValueError(f"{len(ids)} author blocks cannot fill {n_folds} folds")
    random.Random(seed).shuffle(ids)
    ids.sort(key=lambda b: -sizes[b])                          # stable: the shuffle orders blocks of one size
    load, fold_of = [0] * n_folds, {}
    for b in ids:
        f = min(range(n_folds), key=lambda i: (load[i], i))
        fold_of[b] = f
        load[f] += sizes[b]
    return {p: fold_of[b] for p, b in blocks.items()}


def paper_curve(scores: dict[int, float], votes: dict[int, int] | None, outcome: Callable[[list[int]], tuple[int, int]]) -> dict:
    """``{"levels": the paper's distinct scores, highest first, "rows": [{"tau", "selected", "m", "h"}]}``: the first
    row is select nobody (tau None), then one row per distinct selection, at the highest score that gives it; a score
    whose selection equals the one above (an option without a vote, scheme B) gets no row. ``outcome(selected)`` gives
    (M, H) and is called once per row."""
    m, h = outcome([])
    rows, previous = [{"tau": NOBODY, "selected": [], "m": m, "h": h}], []
    levels = sorted(set(scores.values()), reverse=True)
    for level in levels:
        selected = threshold(scores, level, votes)
        if selected == previous:
            continue
        m, h = outcome(selected)
        rows.append({"tau": level, "selected": selected, "m": m, "h": h})
        previous = selected
    return {"levels": levels, "rows": rows}


def outcome_at(curve: dict, tau: float | None) -> dict:
    """The row in force at ``tau``: the one of the lowest tau >= ``tau``, or select nobody."""
    if tau is NOBODY:
        return curve["rows"][0]
    above = [r for r in curve["rows"][1:] if r["tau"] >= tau]
    return min(above, key=lambda r: r["tau"]) if above else curve["rows"][0]


def fit_tau(curves: dict[str, dict], greedy_h: dict[str, int]) -> dict:
    """``{"tau", "m", "h", "budget", "n_taus"}`` over the papers of ``curves`` (module docstring). The taus are swept
    from the highest down, each paper's (M, H) changing only at its own rows. A paper without a greedy H is refused."""
    missing = sorted(set(curves) - set(greedy_h))
    if missing:
        raise ValueError(f"no greedy H for papers {missing[:5]}")
    budget = sum(greedy_h[p] for p in curves)
    m = sum(c["rows"][0]["m"] for c in curves.values())
    h = sum(c["rows"][0]["h"] for c in curves.values())
    steps = sorted(((r["tau"], r["m"] - before["m"], r["h"] - before["h"])
                    for c in curves.values() for before, r in zip(c["rows"], c["rows"][1:])), key=lambda e: -e[0])
    taus = sorted({level for c in curves.values() for level in c["levels"]}, reverse=True)
    best = {"tau": NOBODY, "m": m, "h": h} if h <= budget else None
    i = 0
    for tau in taus:
        while i < len(steps) and steps[i][0] >= tau:
            m, h, i = m + steps[i][1], h + steps[i][2], i + 1
        if h <= budget and (best is None or m > best["m"] or (m == best["m"] and h < best["h"])):
            best = {"tau": tau, "m": m, "h": h}
    if best is None:
        raise ValueError(f"no tau keeps H within {budget}, not even selecting nobody")
    return {**best, "budget": budget, "n_taus": len(taus) + 1}


def calibrate(curves: dict[str, dict], greedy_h: dict[str, int], folds: dict[str, int]) -> dict:
    """``{"tau": the refit's, "fit": fit_tau on every paper, "folds": [{"fold", "tau", "papers", "m", "h", "budget",
    "oof_m", "oof_h"}], "oof": {paper: {"fold", "tau"}}}``: per fold the fit on the other folds' papers (m, h, budget:
    that fit's training totals; papers, oof_m, oof_h: the held-out papers under that tau). A paper without a fold is
    refused."""
    missing = sorted(set(curves) - set(folds))
    if missing:
        raise ValueError(f"no fold for papers {missing[:5]}")
    out, oof = [], {}
    for f in sorted({folds[p] for p in curves}):
        train = {p: c for p, c in curves.items() if folds[p] != f}
        fit = fit_tau(train, greedy_h)
        held = [p for p in curves if folds[p] == f]
        at = [outcome_at(curves[p], fit["tau"]) for p in held]
        out.append({"fold": f, "tau": fit["tau"], "papers": len(held), "m": fit["m"], "h": fit["h"], "budget": fit["budget"],
                    "oof_m": sum(r["m"] for r in at), "oof_h": sum(r["h"] for r in at)})
        oof.update({p: {"fold": f, "tau": fit["tau"]} for p in held})
    refit = fit_tau(curves, greedy_h)
    return {"tau": refit["tau"], "fit": refit, "folds": out, "oof": oof}
