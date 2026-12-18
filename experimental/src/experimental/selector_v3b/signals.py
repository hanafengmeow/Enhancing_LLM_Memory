"""B1: the new signals of a pair, all available at inference time, none of them a V2 column (reference/v2_reference.py keeps
those; the A log ratio and its difference stay there and are not repeated here).

Every signal is read from the item's own view: its pool at its K, its supporting starts below its K. Nothing is taken
from a larger K, and a signal the input does not hold is NaN (the ledger counts it), never 0.

    layout        the ordered column names and their groups for the settings' prefix shares
    pair_matrix   the matrix over the items' pairs, the pair keys, and per row the largest start index it read
    field_availability   per raw candidate field, how many candidates hold it

Columns are ``old_<signal>`` (the incumbent), ``new_<signal>`` (the challenger), ``d_<signal>`` (new minus old), a
few pair-level ones, and ``pool_<signal>`` (the same for every pair of an item). Groups keep correlated
transformations of one signal together, so a later selection can take or drop them as one.

Worked example (fixtures p-basic, K 8; Bob Kay: frequency 1, start [0]; Dee Roe: frequency 4, starts [1, 2, 3, 5]):
    d_freq_count = 3; first_start_frac old 0/8, new 1/8; with the prefix shares 0.25 and 0.5 the first 2 and 4
    starts are read again: Bob Kay 1/2 and 1/4, Dee Roe 1/2 and 3/4, so the two are level after 2 starts and Dee Roe
    leads after 4 and at K: prefix_lead_flips = 1.
"""

from __future__ import annotations

import math

import numpy as np

from . import contract
from .adapter import A_FIELDS, PATH_FIELDS, SPAN_FIELDS

NAN = math.nan
# (signal, group, also the difference new - old); one old_ and one new_ column each
CANDIDATE = (
    ("freq_count", "b1_frequency", True), ("freq_mention_share", "b1_frequency", False),
    ("first_start_frac", "b1_support", True), ("last_start_frac", "b1_support", False),
    ("start_spread", "b1_support", False), ("mean_start_frac", "b1_support", True),
    ("late_start_share", "b1_support", False),
    ("n_freq_tied", "b1_ties", False), ("freq_level_rank", "b1_relative_rank", True),
    ("freq_gap_to_top", "b1_margin", False), ("a_gap_to_top", "b1_margin", False),
    ("a_minus_pool_median", "b1_margin", False),
    ("a_l_yes", "b1_a_labels", True), ("a_l_no", "b1_a_labels", True), ("a_label_mass", "b1_a_labels", True),
    ("path_fmean_mean", "b1_path", True), ("path_fsum_max", "b1_path", True), ("start_rank_mean", "b1_path", True),
    ("start_logp_max", "b1_path", True), ("rel_pos_mean", "b1_path", True),
    ("span_logp_mean_avg", "b1_span_tokens", True), ("span_token_count", "b1_span_tokens", False),
    ("span_first_minus_mean", "b1_path_vs_span", False),
    ("n_chars", "b1_length", True), ("n_words", "b1_length", True), ("has_initial", "b1_length", False),
)
PAIR = (
    ("pair_freq_tie", "b1_ties"), ("new_is_sole_top", "b1_ties"),
    ("new_freq_rank_in_challengers", "b1_relative_rank"), ("new_a_rank_in_challengers", "b1_relative_rank"),
    ("old_a_rank_in_incumbents", "b1_relative_rank"),
    ("new_a_gap_to_next", "b1_margin"), ("new_a_minus_best_incumbent_a", "b1_margin"),
    ("new_a_minus_worst_incumbent_a", "b1_margin"),
    ("freq_a_direction", "b1_agreement"), ("new_tops_challengers_in_both", "b1_agreement"),
    ("prefix_lead_flips", "b1_prefix_stability"),
    ("d_span_logp_min_max", "b1_span_tokens"), ("d_span_cov_frac", "b1_span_tokens"),
    ("d_span_minus_path_fmean", "b1_path_vs_span"),
)
POOL = (("pool_freq_entropy", "b1_pool_shape"), ("pool_freq_hhi", "b1_pool_shape"),
        ("pool_top_freq_frac", "b1_pool_shape"), ("pool_n_top_tied", "b1_pool_shape"),
        ("pool_singleton_frac", "b1_pool_shape"), ("pool_a_std", "b1_pool_shape"),
        ("pool_freq_a_rank_corr", "b1_agreement"))
RAW_FIELDS = ("frequency", "support_starts", *A_FIELDS, *PATH_FIELDS, *SPAN_FIELDS, "span_len")


def _prefix_signals(settings: dict) -> list[str]:
    shares = list(settings["prefix_shares"])
    if not shares or any(not 0.0 < s < 1.0 for s in shares) or len(set(shares)) != len(shares):
        raise ValueError(f"prefix shares {shares}: distinct shares of K strictly between 0 and 1")
    return [f"freq_frac_p{round(100 * s):02d}" for s in shares]


def layout(settings: dict) -> tuple[list[str], dict[str, list[str]]]:
    """``(the ordered column names, {group: its names})`` for the settings' prefix shares."""
    names, groups = [], {}

    def add(name: str, group: str) -> None:
        names.append(name)
        groups.setdefault(group, []).append(name)

    candidate = [*CANDIDATE, *((s, "b1_prefix_stability", True) for s in _prefix_signals(settings))]
    for signal, group, diff in candidate:
        for prefix in ("old_", "new_", *(("d_",) if diff else ())):
            add(prefix + signal, group)
    for name, group in (*PAIR, *POOL):
        add(name, group)
    contract.check_feature_names(names)
    return names, groups


def _num(value) -> float:
    return NAN if value is None else float(value)


def _rank_corr(xs: list[float], ys: list[float]) -> float:
    """Spearman's rank correlation (ties share their mean rank); NaN for under three pairs or a constant side."""
    if len(xs) < 3:
        return NAN
    ranks = []
    for vals in (xs, ys):
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        r = [0.0] * len(vals)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            for t in range(i, j + 1):
                r[order[t]] = 0.5 * (i + j)
            i = j + 1
        ranks.append(r)
    if len(set(ranks[0])) < 2 or len(set(ranks[1])) < 2:
        return NAN
    return float(np.corrcoef(ranks[0], ranks[1])[0, 1])


def _pool(item: dict) -> dict:
    """What every pair of the item shares: the pool's frequency shape, its A statistics, its two sides."""
    cands, k = item["candidates"], item["k"]
    freqs = [c["frequency"] for c in cands]
    scores = [c["a_score"] for c in cands if c["a_score"] is not None]
    mentions, levels = sum(freqs), sorted(set(freqs), reverse=True)
    shares = [f / mentions for f in freqs]
    held = {i["candidate_id"] for i in item["incumbents"] if i["candidate_id"] is not None}
    scored = [c for c in cands if c["a_score"] is not None]
    return {
        "k": k, "mentions": mentions, "top_freq": max(freqs), "freq_counts": {f: freqs.count(f) for f in levels},
        "level_rank": {f: (i / (len(levels) - 1) if len(levels) > 1 else 0.0) for i, f in enumerate(levels)},
        "top_a": max(scores) if scores else NAN, "median_a": float(np.median(scores)) if scores else NAN,
        "sorted_a": sorted(scores, reverse=True),
        "challengers": [c for c in cands if c["candidate_id"] not in held],
        "incumbents": [c for c in cands if c["candidate_id"] in held],
        "values": {
            "pool_freq_entropy": (-sum(p * math.log(p) for p in shares) / math.log(len(cands))
                                  if len(cands) > 1 else 0.0),
            "pool_freq_hhi": sum(p * p for p in shares), "pool_top_freq_frac": max(freqs) / k,
            "pool_n_top_tied": float(freqs.count(max(freqs))), "pool_singleton_frac": freqs.count(1) / len(cands),
            "pool_a_std": float(np.std(scores)) if scores else NAN,
            "pool_freq_a_rank_corr": _rank_corr([float(c["frequency"]) for c in scored],
                                                [c["a_score"] for c in scored]),
        },
    }


def _candidate(c: dict, pool: dict, prefixes: dict[str, int]) -> dict:
    """One candidate's signals; NaN where the input holds no value."""
    k, a, starts, words = pool["k"], _num(c["a_score"]), c["support_starts"], c["text"].split()
    out = {
        "freq_count": float(c["frequency"]), "freq_mention_share": c["frequency"] / pool["mentions"],
        "n_freq_tied": float(pool["freq_counts"][c["frequency"]] - 1),
        "freq_level_rank": pool["level_rank"][c["frequency"]],
        "freq_gap_to_top": (pool["top_freq"] - c["frequency"]) / k,
        "a_gap_to_top": pool["top_a"] - a, "a_minus_pool_median": a - pool["median_a"],
        "a_l_yes": _num(c["a_l_yes"]), "a_l_no": _num(c["a_l_no"]), "a_label_mass": _num(c["a_label_mass"]),
        **{f: _num(c[f]) for f in ("path_fmean_mean", "path_fsum_max", "start_rank_mean", "start_logp_max",
                                   "rel_pos_mean", "span_logp_mean_avg")},
        "span_token_count": _num(c.get("span_len")),
        "span_first_minus_mean": _num(c["span_first_tok_logp_max"]) - _num(c["span_logp_mean_max"]),
        "n_chars": float(len(c["text"])), "n_words": float(len(words)),
        "has_initial": float(any(len(w.rstrip(".")) == 1 for w in words)),
    }
    if starts is None:
        support = dict.fromkeys(("first_start_frac", "last_start_frac", "start_spread", "mean_start_frac",
                                 "late_start_share", *prefixes), NAN)
    else:
        support = {"first_start_frac": starts[0] / k, "last_start_frac": starts[-1] / k,
                   "start_spread": (starts[-1] - starts[0]) / k, "mean_start_frac": sum(starts) / len(starts) / k,
                   "late_start_share": sum(1 for s in starts if 2 * s >= k) / len(starts),
                   **{name: sum(1 for s in starts if s < p) / p for name, p in prefixes.items()}}
    return {**out, **support}


def _worse_than(value: float, others: list[float]) -> float:
    """The share of ``others`` strictly above ``value`` (0: nobody is better); NaN without a value."""
    if math.isnan(value):
        return NAN
    return sum(1 for o in others if o > value) / max(1, len(others) - 1)


def _pair(old: dict, new: dict, so: dict, sn: dict, pool: dict, prefixes: dict[str, int]) -> dict:
    a_old, a_new = _num(old["a_score"]), _num(new["a_score"])
    d_freq, d_a = new["frequency"] - old["frequency"], a_new - a_old
    ch, inc = pool["challengers"], pool["incumbents"]
    ch_a = [c["a_score"] for c in ch if c["a_score"] is not None]
    inc_a = [c["a_score"] for c in inc if c["a_score"] is not None]
    lower = [s for s in pool["sorted_a"] if s < a_new]
    if math.isnan(d_a):
        direction = NAN
    else:
        direction = 1.0 if d_freq > 0 and d_a > 0 else -1.0 if d_freq < 0 and d_a < 0 else 0.0
    if old["support_starts"] is None or new["support_starts"] is None:
        flips = NAN
    else:
        sign = (d_freq > 0) - (d_freq < 0)
        at = [sum(1 for s in new["support_starts"] if s < p) - sum(1 for s in old["support_starts"] if s < p)
              for p in prefixes.values()]
        flips = float(sum(1 for d in at if (d > 0) - (d < 0) != sign))
    return {
        "pair_freq_tie": float(d_freq == 0),
        "new_is_sole_top": float(new["frequency"] == pool["top_freq"] and pool["freq_counts"][pool["top_freq"]] == 1),
        "new_freq_rank_in_challengers": _worse_than(float(new["frequency"]), [float(c["frequency"]) for c in ch]),
        "new_a_rank_in_challengers": _worse_than(a_new, ch_a),
        "old_a_rank_in_incumbents": _worse_than(a_old, inc_a),
        "new_a_gap_to_next": a_new - lower[0] if lower else NAN,
        "new_a_minus_best_incumbent_a": a_new - max(inc_a) if inc_a else NAN,
        "new_a_minus_worst_incumbent_a": a_new - min(inc_a) if inc_a else NAN,
        "freq_a_direction": direction,
        "new_tops_challengers_in_both": (NAN if math.isnan(a_new) else float(
            new["frequency"] == max(c["frequency"] for c in ch) and a_new == max(ch_a))),
        "prefix_lead_flips": flips,
        "d_span_logp_min_max": _num(new["span_logp_min_max"]) - _num(old["span_logp_min_max"]),
        "d_span_cov_frac": _num(new["span_cov_frac"]) - _num(old["span_cov_frac"]),
        "d_span_minus_path_fmean": _num(new["span_minus_path_fmean"]) - _num(old["span_minus_path_fmean"]),
    }


def pair_matrix(items: list[dict], pairs_per_item: list[list[dict]], settings: dict):
    """``(X [pairs, columns] float64 with NaN for an unavailable signal, the ordered names, the pair keys in row
    order, per row the largest start index its signals read or None)``. Every item and its pairs are checked against
    the contract first, so a start beyond the view's K never reaches a signal."""
    names, _ = layout(settings)
    if len(items) != len(pairs_per_item):
        raise ValueError(f"{len(items)} items for {len(pairs_per_item)} pair lists")
    rows, keys, used = [], [], []
    for item, item_pairs in zip(items, pairs_per_item):
        contract.check_item(item)
        contract.check_pairs(item_pairs, item)
        if not item_pairs:
            continue
        pool = _pool(item)
        prefixes = {name: max(1, int(item["k"] * share))
                    for name, share in zip(_prefix_signals(settings), settings["prefix_shares"])}
        by_id = {c["candidate_id"]: c for c in item["candidates"]}
        signals = {cid: _candidate(c, pool, prefixes) for cid, c in by_id.items()}
        slots = {i["slot"]: i["candidate_id"] for i in item["incumbents"]}
        for p in item_pairs:
            old_id, new_id = slots[p["incumbent_slot"]], p["candidate_id"]
            so, sn = signals[old_id], signals[new_id]
            row = {**{f"old_{s}": v for s, v in so.items()}, **{f"new_{s}": v for s, v in sn.items()},
                   **{f"d_{s}": sn[s] - so[s] for s in so},
                   **_pair(by_id[old_id], by_id[new_id], so, sn, pool, prefixes), **pool["values"]}
            rows.append([row[n] for n in names])
            keys.append(contract.pair_key(p))
            starts = [s for c in (by_id[old_id], by_id[new_id]) for s in (c["support_starts"] or [])]
            used.append(max(starts) if starts else None)
    return np.asarray(rows, dtype=np.float64).reshape(len(rows), len(names)), names, keys, used


def field_availability(items: list[dict]) -> list[dict]:
    """Per raw candidate field: the candidates, how many hold a value, the rate, and the state: "available",
    "partly available" or "absent from the input" (no candidate holds it: its signals are NaN columns)."""
    cands = [c for item in items for c in item["candidates"]]
    rows = []
    for field in RAW_FIELDS:
        have = sum(1 for c in cands if c.get(field) is not None)
        state = ("available" if cands and have == len(cands) else "absent from the input" if have == 0
                 else "partly available")
        rows.append({"field": field, "n_candidates": len(cands), "n_available": have,
                     "rate": have / len(cands) if cands else None, "state": state})
    return rows
