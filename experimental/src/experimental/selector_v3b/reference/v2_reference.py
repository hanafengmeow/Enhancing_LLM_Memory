"""The V2 reference, pinned: its pair membership and its 22 base + 19 path + 17 span columns, on selector_v3_1 items.

A copy of carbon-selector 03b71c73 (learned_revision/features.py pair_feature_matrix "full",
learned_revision_gen/features.py pair_gen_feature_matrix, learned_revision_gen/matching.py build_expanded_pairs),
which is not in main; tests/selector_v3b/reference/test_v2_reference.py holds it to the source value for value. It is frozen:
a new signal goes into signals.py, never into these columns.

    pairs     per matched incumbent slot, in slot order, the top ``max_challengers`` non-incumbents (by frequency, then
              path probability sum, then A, then the smaller option id) that are at least as frequent as the incumbent
              (strictly more when equal frequency is not allowed)
    matrix    the three nested controls: freq_a (22 columns), freq_a_path (+19 = 41), freq_a_path_span (+17 = 58)

V2 wrote 0 where a signal was unavailable (a span that could not be aligned, a difference with one side missing, a
z-score of a pool with under two values). The copy does the same, to stay the reference, and ``zero_filled`` marks
every such cell, so the audit counts them as missing and not as measured zeros.

Worked example (fixtures p-basic, K 8): Greedy "Ann Lee; Bob Kay; Cy Poe"; Ann Lee has frequency 5 and no challenger
reaches it; Bob Kay has frequency 1, so its pairs are Dee Roe (4), A. Lee (3), Fay Orr (2), Eve Fox (1); Cy Poe is not
in the pool and has no pair. The pair (Bob Kay, Dee Roe) has old_freq_frac 1/8, new_freq_frac 4/8, dfreq_frac 3/8.
"""

from __future__ import annotations

import math

import numpy as np

from .. import contract

BASE = ("old_freq_frac", "new_freq_frac", "dfreq_frac", "old_a", "new_a", "da",
        "freq_log_ratio", "old_is_singleton", "new_is_singleton", "old_p_yes", "new_p_yes", "dp_yes",
        "old_a_z", "new_a_z", "old_a_rank_pct", "new_a_rank_pct", "old_freq_rank_pct", "new_freq_rank_pct",
        "pair_rank_frac", "pool_n_options_log", "greedy_n_names", "greedy_present_frac")
PATH = ("old_has_path", "new_has_path", "old_path_prob_sum", "new_path_prob_sum", "d_path_prob_sum",
        "old_path_mean_prob_sum", "new_path_mean_prob_sum", "d_path_mean_prob_sum",
        "old_path_fmean_max", "new_path_fmean_max", "d_path_fmean_max", "old_path_fmean_z", "new_path_fmean_z",
        "old_start_rank_min", "new_start_rank_min", "d_start_rank_min",
        "old_first_pos_frac", "new_first_pos_frac", "old_cand0_present")
SPAN = ("old_has_span", "new_has_span", "both_have_span", "old_span_cov_frac", "new_span_cov_frac",
        "old_span_logp_mean_max", "new_span_logp_mean_max", "d_span_logp_mean_max",
        "old_span_logp_z", "new_span_logp_z", "old_span_logp_min_max", "new_span_logp_min_max",
        "old_span_first_tok_logp_max", "new_span_first_tok_logp_max", "d_span_first_tok",
        "old_span_minus_path_fmean", "new_span_minus_path_fmean")
FEATURE_SETS = {"freq_a": BASE, "freq_a_path": BASE + PATH, "freq_a_path_span": BASE + PATH + SPAN}
GROUPS = {"v2_base": list(BASE), "v2_path": list(PATH), "v2_span": list(SPAN)}


def pairs(item: dict, max_challengers: int, allow_equal_frequency: bool) -> list[dict]:
    """The item's V2 pairs as contract pair rows (the key and ``old_candidate_id``), in V2's order. Refuses a pool
    in which a candidate has no A: the order of the challengers reads it."""
    contract.check_item(item)
    _need_a(item)
    _need_signals(item, "has_path", "the order of the top challengers")
    held = {i["candidate_id"] for i in item["incumbents"] if i["candidate_id"] is not None}
    by_id = {c["candidate_id"]: c for c in item["candidates"]}
    top = sorted((c for c in item["candidates"] if c["candidate_id"] not in held),
                 key=lambda c: (-c["frequency"], -(c["path_prob_sum"] or 0.0), -c["a_score"], c["candidate_id"]),
                 )[:max_challengers]
    out = []
    for inc in item["incumbents"]:
        if inc["candidate_id"] is None:
            continue
        floor = by_id[inc["candidate_id"]]["frequency"]
        for new in top:
            if new["frequency"] > floor or (allow_equal_frequency and new["frequency"] == floor):
                out.append({**{k: item[k] for k in contract.ITEM_KEY}, "incumbent_slot": inc["slot"],
                            "candidate_id": new["candidate_id"], "old_candidate_id": inc["candidate_id"]})
    return out


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def _rank_pcts(values: list[float]) -> list[float]:
    """The 0 .. 1 percentile rank of each value (ties share their mean rank; one value alone has 0.5)."""
    n = len(values)
    if n <= 1:
        return [0.5] * n
    arr = np.asarray(values, dtype=float)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) / (n - 1)
        i = j + 1
    return [float(r) for r in ranks]


def _zscores(cands: list[dict], field: str, flag: str) -> dict[int, tuple[float, bool]]:
    """``{candidate: (z-score within the pool of the candidates that have the signal, zero-filled?)}``; 0 for a
    candidate without the signal and for a pool with under two values."""
    vals = [c[field] for c in cands if c[flag] == 1]
    if len(vals) < 2:
        return {c["candidate_id"]: (0.0, True) for c in cands}
    mu, sd = float(np.mean(vals)), float(np.std(vals))
    if sd < 1e-6:
        sd = 1.0
    return {c["candidate_id"]: ((c[field] - mu) / sd, False) if c[flag] == 1 else (0.0, True) for c in cands}


def _need_a(item: dict) -> None:
    if any(c["a_score"] is None for c in item["candidates"]):
        raise contract.ContractError(f"item {item['item_id']!r}: the V2 reference needs A for every candidate")


def _need_signals(item: dict, flag: str, what: str) -> None:
    """Refuses an item whose source did not export the path (or span) signals: None is unknown, not "none"."""
    if any(c[flag] is None for c in item["candidates"]):
        raise contract.ContractError(f"item {item['item_id']!r}: {flag[4:]} signals were not exported for this "
                                     f"view; {what} needs them")


def _pool(item: dict) -> dict:
    cands = item["candidates"]
    _need_a(item)
    scores = [c["a_score"] for c in cands]
    std = float(np.std(scores)) if scores else 1.0
    ids = [c["candidate_id"] for c in cands]
    n_inc = len(item["incumbents"])
    present = sum(1 for i in item["incumbents"] if i["candidate_id"] is not None)
    return {"k": max(1, item["k"]), "by_id": dict(zip(ids, cands)),
            "mean_a": float(np.mean(scores)) if scores else 0.0, "std_a": 1.0 if std < 1e-6 else std,
            "a_rank": dict(zip(ids, _rank_pcts(scores))),
            "f_rank": dict(zip(ids, _rank_pcts([float(c["frequency"]) for c in cands]))),
            "n_log": math.log1p(len(cands)), "n_names": float(n_inc),
            "present_frac": float(present / n_inc) if n_inc else 0.0,
            "fmean_z": _zscores(cands, "path_fmean_max", "has_path"),
            "span_z": _zscores(cands, "span_logp_mean_max", "has_span")}


def _base(old: dict, new: dict, st: dict, index: int, n_pairs: int) -> list[tuple[float, bool]]:
    k, a_old, a_new = st["k"], old["a_score"], new["a_score"]
    old_frac, new_frac = old["frequency"] / k, new["frequency"] / k
    p_old, p_new = _sigmoid(a_old), _sigmoid(a_new)
    row = [old_frac, new_frac, new_frac - old_frac, a_old, a_new, a_new - a_old,
           math.log((new["frequency"] + 0.5) / (old["frequency"] + 0.5)),
           float(old["frequency"] == 1), float(new["frequency"] == 1), p_old, p_new, p_new - p_old,
           (a_old - st["mean_a"]) / st["std_a"], (a_new - st["mean_a"]) / st["std_a"],
           st["a_rank"][old["candidate_id"]], st["a_rank"][new["candidate_id"]],
           st["f_rank"][old["candidate_id"]], st["f_rank"][new["candidate_id"]],
           float(index) / n_pairs, st["n_log"], st["n_names"], st["present_frac"]]
    return [(v, False) for v in row]


def _get(cand: dict, field: str) -> tuple[float, bool]:
    """A candidate's signal as V2 wrote it: the value, or 0 with the zero-filled mark when it is unavailable."""
    return (0.0, True) if cand[field] is None else (float(cand[field]), False)


def _diff(new: tuple[float, bool], old: tuple[float, bool], both: bool = True) -> tuple[float, bool]:
    return (new[0] - old[0], new[1] or old[1]) if both else (0.0, True)


def _path(old: dict, new: dict, st: dict) -> list[tuple[float, bool]]:
    both = bool(old["has_path"] and new["has_path"])
    get = {f: (_get(old, f), _get(new, f)) for f in ("path_prob_sum", "path_mean_prob_sum", "path_fmean_max",
                                                     "start_rank_min", "first_pos_frac")}
    return [(float(old["has_path"]), False), (float(new["has_path"]), False),
            *get["path_prob_sum"], _diff(*reversed(get["path_prob_sum"])),
            *get["path_mean_prob_sum"], _diff(*reversed(get["path_mean_prob_sum"])),
            *get["path_fmean_max"], _diff(*reversed(get["path_fmean_max"]), both),
            st["fmean_z"][old["candidate_id"]], st["fmean_z"][new["candidate_id"]],
            *get["start_rank_min"], _diff(*reversed(get["start_rank_min"]), both),
            *get["first_pos_frac"], _get(old, "cand0_present")]


def _span(old: dict, new: dict, st: dict) -> list[tuple[float, bool]]:
    both = old["has_span"] == 1 and new["has_span"] == 1
    get = {f: (_get(old, f), _get(new, f)) for f in ("span_cov_frac", "span_logp_mean_max", "span_logp_min_max",
                                                     "span_first_tok_logp_max", "span_minus_path_fmean")}
    return [(float(old["has_span"]), False), (float(new["has_span"]), False), (float(both), False),
            *get["span_cov_frac"],
            *get["span_logp_mean_max"], _diff(*reversed(get["span_logp_mean_max"]), both),
            st["span_z"][old["candidate_id"]], st["span_z"][new["candidate_id"]],
            *get["span_logp_min_max"],
            *get["span_first_tok_logp_max"], _diff(*reversed(get["span_first_tok_logp_max"]), both),
            *get["span_minus_path_fmean"]]


def _build(items: list[dict], pairs_per_item: list[list[dict]], feature_set: str):
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"unknown feature set {feature_set!r}: one of {sorted(FEATURE_SETS)}")
    if len(items) != len(pairs_per_item):
        raise ValueError(f"{len(items)} items for {len(pairs_per_item)} pair lists")
    names = FEATURE_SETS[feature_set]
    rows, keys = [], []
    for item, item_pairs in zip(items, pairs_per_item):
        contract.check_item(item)
        contract.check_pairs(item_pairs, item)
        if not item_pairs:
            continue
        if feature_set != "freq_a":
            _need_signals(item, "has_path", f"the feature set {feature_set}")
        if feature_set == "freq_a_path_span":
            _need_signals(item, "has_span", f"the feature set {feature_set}")
        st = _pool(item)
        slots = {i["slot"]: i["candidate_id"] for i in item["incumbents"]}
        for index, p in enumerate(item_pairs):
            old, new = st["by_id"][slots[p["incumbent_slot"]]], st["by_id"][p["candidate_id"]]
            row = _base(old, new, st, index, len(item_pairs))
            if feature_set != "freq_a":
                row += _path(old, new, st)
            if feature_set == "freq_a_path_span":
                row += _span(old, new, st)
            rows.append(row)
            keys.append(contract.pair_key(p))
    values = np.asarray([[v for v, _ in r] for r in rows], dtype=np.float64).reshape(len(rows), len(names))
    filled = np.asarray([[f for _, f in r] for r in rows], dtype=bool).reshape(len(rows), len(names))
    return values, filled, names, keys


def matrix(items: list[dict], pairs_per_item: list[list[dict]], feature_set: str):
    """``(X [pairs, columns] float64, the ordered names, the pair keys in row order)`` of a feature set, over the
    items in their order and each item's pairs in theirs."""
    values, _, names, keys = _build(items, pairs_per_item, feature_set)
    return values, names, keys


def zero_filled(items: list[dict], pairs_per_item: list[list[dict]], feature_set: str) -> np.ndarray:
    """The cells of ``matrix`` where V2 wrote 0 for an unavailable signal (module docstring), as a bool array."""
    return _build(items, pairs_per_item, feature_set)[1]
