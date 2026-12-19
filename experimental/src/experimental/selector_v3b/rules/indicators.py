"""B3: the historical replacement rules as 0/1 decision indicators of a pair, apart from the raw scores they read.

Each column says whether one rule's condition holds for one (incumbent slot, challenger) pair. It is a pair
indicator, not a policy's output: a policy also pairs, resolves conflicts between pairs and re-parses the answer, and
none of that is here. The rules are historical controls; nothing in them is tuned, and the cut-off columns, whose
thresholds were fitted on the old split's validation labels, are controls only and never columns to fit
(``control_only``).

Definitions: the inventory's history_1218/INDEX.md ("RGR full CPU replay, 2026-12-18"; "Scoring and reuse"), the V2
code learned_revision/proposals.py at carbon-selector 03b71c73, history_notes.csv (the tie policy), and Codex's
reading of the original replay (2026-12-18), which settled what the written description left open: the median is
the median A of the whole pool with old <= median < new; a gap needs new > old and a difference of at least the
gap; cross is old < 0 < new; a re-selection orders by score or frequency descending and breaks ties by the smaller
original option; the top filter's probability is, per name, the log-sum-exp of forward_sum over all valid paths that
wrote the name (a path counts a name once), ordered descending then by the smaller option, cut at N and then
re-selected by A; a cut-off is "at least tau" and its frequency is candidates / K. c = frequency (starts that wrote
the name), a = A = log P(Yes) - log P(No), b = the B selection rate, p = path_prob_sum (the softmax of forward_sum
summed over the name's paths: the same order as the log-sum-exp, both being the name's share of one total).

    pairing        zip_pairs: pool incumbents from the rarest (equal frequency: the later option first) paired once
                   with non-incumbents from the most frequent (equal frequency: the earlier option first);
                   strict_zip_pairs keeps the pairs with c_new > c_old, the historical proposals
    frequency      greedy: never replace (always 0). freq: c_new > c_old
    a_rules        rgr (the earlier "veto"): freq and a_new > a_old. gap<g>: rgr and a_new - a_old >= g. neg: rgr and
                   a_old < 0. cross: rgr and a_old < 0 < a_new. median: rgr and a_old <= the median A of the whole
                   pool < a_new. loo: a_new > a_old and c_new - c_old >= loo_min_extra_frequency
    b_rules        vote: freq and b_new > b_old (B in place of A). both / either: freq and both A and B / at least one
                   support the challenger. only_a, only_b, neither: the three exclusive rest subsets of freq
    tie_policy     tie: c_new == c_old. tie_top: a tie at the pool's highest frequency. tie_gap<g>, tie_top_gap<g>:
                   the same and a_new - a_old >= tie_gap (the note: only when Greedy ties the most frequent
                   candidates does recognition compare them; replace only when the new score is at least 6 higher)
    equal_count    equal_a / equal_freq: re-select as many names as Greedy wrote, the pool's top by A / by frequency;
                   1 when the challenger is in that selection and the incumbent is not
    probability_top_filter   prob: p_new > p_old. top_prob<N> / top_freq<N>: the challenger is among the pool's top N
                   by p / by frequency. top_prob<N>_then_a: within the top N by p, re-select by A as many names as
                   Greedy wrote; 1 when the challenger is re-selected and the incumbent is not
    tuned_cutoffs  a_cutoff_old / _new: the incumbent's / the challenger's a is at least the view's historical tau;
                   freq_cutoff_old / _new: the same for c / K. The tau is the one of the item's task, model and K (settings
                   b3.cutoffs: 18 runs); a view without one has NaN here and is reported unavailable

Worked example (fixtures p-basic): Bob Kay (c 1, a -2.0) <- Dee Roe (c 4, a 2.5), pool median A 1.0: freq 1, rgr 1,
gap2 1, gap4 1, gap6 0 (4.5 < 6), neg 1, cross 1, median 1, loo 1 (3 more starts), tie 0; with b 0.25 <- 0.5: vote 1,
both 1, either 1, only_a 0, only_b 0, neither 0; Greedy wrote 3 names and Dee Roe is in the top 3 by A and by
frequency while Bob Kay is in neither: equal_a 1, equal_freq 1; p 0.05 <- 0.20: prob 1; the top 3 by p are Ann Lee,
Dee Roe and A. Lee, all re-selected: top_prob3_then_a 1.

A cell is NaN whenever a signal its rule reads is unavailable (a missing A or p of the pair, a pool statistic with a
candidate's signal missing, no B rates for the view, no historical tau for the view), also where another condition
already fails: never a guessed 0. Add and delete are another action space (actions.py) and never columns here.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

from .. import contract

REQUIRED = ("gaps", "loo_min_extra_frequency", "tie_gap", "top_filter_prob_sizes", "top_filter_freq_sizes",
            "cutoffs")
GROUPS = {          # group -> column names in order; {key} is one name per value of that setting
    "b3_frequency": ("rule_greedy", "rule_freq"),
    "b3_a_rules": ("rule_rgr", "rule_gap{gaps}", "rule_neg", "rule_cross", "rule_median", "rule_loo"),
    "b3_b_rules": ("rule_vote", "rule_both", "rule_either", "rule_only_a", "rule_only_b", "rule_neither"),
    "b3_tie_policy": ("rule_tie", "rule_tie_top", "rule_tie_gap{tie_gap}", "rule_tie_top_gap{tie_gap}"),
    "b3_equal_count": ("rule_equal_a", "rule_equal_freq"),
    "b3_probability_top_filter": ("rule_prob", "rule_top_prob{top_filter_prob_sizes}",
                                  "rule_top_prob{top_filter_prob_sizes}_then_a",
                                  "rule_top_freq{top_filter_freq_sizes}"),
    "b3_tuned_cutoffs": ("rule_a_cutoff_old", "rule_a_cutoff_new", "rule_freq_cutoff_old", "rule_freq_cutoff_new"),
}
CONTROL_ONLY = GROUPS["b3_tuned_cutoffs"]       # thresholds fitted on the old split's labels: never columns to fit
HISTORICAL_CONTROLS = ("rule_gap{gaps}", "rule_tie_gap{tie_gap}", "rule_tie_top_gap{tie_gap}", *CONTROL_ONLY)
OPTIONAL_INPUTS = {name: "not computed here: needs its own provenance and availability check"
                   for name in ("reverse_scoring", "hidden_states", "gen_select_temperatures", "jlens")}
A_PAIR = "a_score missing for a candidate of the pair"
A_POOL = "a pool statistic needs every candidate's a_score"
B_VIEW = "no B rates for this view (no complete B run): unavailable"
B_PAIR = "no B rate for a candidate of the pair"
P_PAIR = "path_prob_sum missing for a candidate of the pair"
P_POOL = "a pool ranking needs every candidate's path_prob_sum"
NO_TAU = "no historical calibration for this task, model and K (settings b3.cutoffs)"


def check_settings(settings: dict, required=REQUIRED) -> None:
    missing = [k for k in required if k not in settings]
    if missing:
        raise contract.ContractError(f"b3 settings: missing {missing} (config/selector_v3b/selector_v3b.yaml, b3)")


def _num(value) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


def expand(template: str, settings: dict) -> list[str]:
    """The column names of one template: ``rule_gap{gaps}`` with gaps [2, 4] -> rule_gap2, rule_gap4."""
    m = re.search(r"\{(\w+)\}", template)
    if not m:
        return [template]
    value = settings[m.group(1)]
    return [template.replace(m.group(0), _num(v)) for v in (value if isinstance(value, list) else [value])]


def groups(settings: dict) -> dict[str, list[str]]:
    """``{group: its column names}`` for the settings' gaps and top-filter sizes."""
    check_settings(settings)
    return {g: [n for t in templates for n in expand(t, settings)] for g, templates in GROUPS.items()}


def names(settings: dict) -> tuple[str, ...]:
    """The produced columns in order (group by group)."""
    return tuple(n for members in groups(settings).values() for n in members)


def historical_controls(settings: dict) -> list[str]:
    """The columns that are historical controls, not values to tune."""
    check_settings(settings)
    return [n for t in HISTORICAL_CONTROLS for n in expand(t, settings)]


def control_only(settings: dict) -> list[str]:
    """The columns that may be reported beside a model and never fitted: the cut-offs, whose thresholds were tuned on
    the old split's validation labels."""
    check_settings(settings)
    return list(CONTROL_ONLY)


def _taus(settings: dict, task: str, model: str, k: int) -> dict:
    """``{"a": tau or None, "freq": tau or None}`` of the view's task, model and K (a threshold fitted on the paper
    task is never read for another task); refuses two runs for one signal."""
    out: dict = {"a": None, "freq": None}
    for run in settings["cutoffs"]["runs"]:
        if (run["task"], run["model"], run["k"]) == (task, model, k):
            if out[run["signal"]] is not None:
                raise contract.ContractError(f"b3.cutoffs: two calibrations for {task} {model} K{k} {run['signal']}")
            out[run["signal"]] = float(run["tau"])
    return out


def zip_pairs(item: dict) -> list[dict]:
    """The historical pairing of one item (module docstring), every pair with the full contract.PAIR_KEY, its
    incumbent's candidate id and its place in the pairing; ties in frequency are kept (strict_zip_pairs drops them)."""
    contract.check_item(item)
    held = {i["candidate_id"]: i["slot"] for i in item["incumbents"] if i["candidate_id"] is not None}
    olds = sorted((c for c in item["candidates"] if c["candidate_id"] in held),
                  key=lambda c: (c["frequency"], -c["candidate_id"]))
    news = sorted((c for c in item["candidates"] if c["candidate_id"] not in held),
                  key=lambda c: (-c["frequency"], c["candidate_id"]))
    view = {k: item[k] for k in contract.ITEM_KEY}
    return [{**view, "incumbent_slot": held[old["candidate_id"]], "candidate_id": new["candidate_id"],
             "old_candidate_id": old["candidate_id"], "pair_idx": idx} for idx, (old, new) in enumerate(zip(olds, news))]


def strict_zip_pairs(item: dict) -> list[dict]:
    """The pairs of zip_pairs whose challenger is strictly more frequent than its incumbent."""
    freq = {c["candidate_id"]: c["frequency"] for c in item["candidates"]}
    return [p for p in zip_pairs(item) if freq[p["candidate_id"]] > freq[p["old_candidate_id"]]]


def _check_rates(b_rates: dict | None) -> dict | None:
    if b_rates is None:
        return None
    for cid, rate in b_rates.items():
        if rate is not None and not (math.isfinite(rate) and 0.0 <= rate <= 1.0):
            raise contract.ContractError(f"candidate {cid}: B rate {rate!r} is not within 0 .. 1 (unavailable is None)")
    return b_rates


def _top(candidates: list[dict], field: str) -> dict[int, int] | None:
    """``{candidate id: rank from 0}`` by ``field`` descending, ties to the smaller original option; None when a
    value is missing."""
    if any(c.get(field) is None for c in candidates):
        return None
    order = sorted(candidates, key=lambda c: (-c[field], c["candidate_id"]))
    return {c["candidate_id"]: rank for rank, c in enumerate(order)}


def _then_a(candidates: list[dict], prob_rank: dict | None, size: int, n_names: int) -> set | None:
    """The candidates re-selected by A (``n_names`` of them) within the pool's top ``size`` by path probability; None
    when a probability or an A of the pool is missing."""
    kept = None if prob_rank is None else [c for c in candidates if prob_rank[c["candidate_id"]] < size]
    rank = None if kept is None else _top(kept, "a_score")
    return None if rank is None else {cid for cid, r in rank.items() if r < n_names}


def _pool(item: dict, settings: dict) -> dict:
    """What the rules read of the whole pool: the highest frequency, the median A, and each candidate's rank by A, by
    frequency and by path probability."""
    cands = item["candidates"]
    scores = [c["a_score"] for c in cands]
    prob_rank = _top(cands, "path_prob_sum")
    return {"max_freq": max((c["frequency"] for c in cands), default=0), "n_names": len(item["incumbents"]),
            "median_a": float(np.median(scores)) if scores and None not in scores else None,
            "a_rank": _top(cands, "a_score"), "freq_rank": _top(cands, "frequency"), "prob_rank": prob_rank,
            "k": item["k"], "taus": _taus(settings, item["task"], item["model"], item["k"]),
            "then_a": {size: _then_a(cands, prob_rank, size, len(item["incumbents"]))
                       for size in settings["top_filter_prob_sizes"]}}


def _cells(old: dict, new: dict, pool: dict, settings: dict, rates: dict | None) -> dict[str, tuple]:
    """``{column: (decision or None, the reason it is unavailable)}`` of one pair."""
    c_old, c_new, a_old, a_new = old["frequency"], new["frequency"], old["a_score"], new["a_score"]
    p_old, p_new = old.get("path_prob_sum"), new.get("path_prob_sum")
    i_old, i_new = old["candidate_id"], new["candidate_id"]
    no_a = A_PAIR if a_old is None or a_new is None else None
    no_a_pool = no_a or (A_POOL if pool["a_rank"] is None else None)
    no_b = B_VIEW if rates is None else (B_PAIR if rates.get(i_old) is None or rates.get(i_new) is None else None)
    no_p = P_PAIR if p_old is None or p_new is None else None
    freq, tie, top = c_new > c_old, c_new == c_old, c_old == pool["max_freq"]
    a_up = None if no_a else a_new > a_old
    gap = None if no_a else a_new - a_old
    b_up = None if no_b else rates[i_new] > rates[i_old]
    n, out = pool["n_names"], {}

    def put(name: str, reason: str | None, decide) -> None:
        out[name] = (None, reason) if reason else (bool(decide()), None)

    put("rule_greedy", None, lambda: False)
    put("rule_freq", None, lambda: freq)
    put("rule_rgr", no_a, lambda: freq and a_up)
    for g in settings["gaps"]:
        put(f"rule_gap{_num(g)}", no_a, lambda g=g: freq and a_up and gap >= g)
    put("rule_neg", no_a, lambda: freq and a_up and a_old < 0)
    put("rule_cross", no_a, lambda: freq and a_up and a_old < 0 < a_new)
    put("rule_median", no_a_pool, lambda: freq and a_up and a_old <= pool["median_a"] < a_new)
    put("rule_loo", no_a, lambda: a_up and c_new - c_old >= settings["loo_min_extra_frequency"])
    put("rule_vote", no_b, lambda: freq and b_up)
    put("rule_both", no_a or no_b, lambda: freq and a_up and b_up)
    put("rule_either", no_a or no_b, lambda: freq and (a_up or b_up))
    put("rule_only_a", no_a or no_b, lambda: freq and a_up and not b_up)
    put("rule_only_b", no_a or no_b, lambda: freq and b_up and not a_up)
    put("rule_neither", no_a or no_b, lambda: freq and not a_up and not b_up)
    tie_gap = _num(settings["tie_gap"])
    put("rule_tie", None, lambda: tie)
    put("rule_tie_top", None, lambda: tie and top)
    put(f"rule_tie_gap{tie_gap}", no_a, lambda: tie and gap >= settings["tie_gap"])
    put(f"rule_tie_top_gap{tie_gap}", no_a, lambda: tie and top and gap >= settings["tie_gap"])
    put("rule_equal_a", A_POOL if pool["a_rank"] is None else None,
        lambda: pool["a_rank"][i_new] < n <= pool["a_rank"][i_old])
    put("rule_equal_freq", None, lambda: pool["freq_rank"][i_new] < n <= pool["freq_rank"][i_old])
    put("rule_prob", no_p, lambda: p_new > p_old)
    for size in settings["top_filter_prob_sizes"]:
        put(f"rule_top_prob{_num(size)}", P_POOL if pool["prob_rank"] is None else None,
            lambda size=size: pool["prob_rank"][i_new] < size)
    for size in settings["top_filter_prob_sizes"]:
        chosen = pool["then_a"][size]
        put(f"rule_top_prob{_num(size)}_then_a",
            (P_POOL if pool["prob_rank"] is None else A_POOL) if chosen is None else None,
            lambda chosen=chosen: i_new in chosen and i_old not in chosen)
    for size in settings["top_filter_freq_sizes"]:
        put(f"rule_top_freq{_num(size)}", None, lambda size=size: pool["freq_rank"][i_new] < size)
    tau_a, tau_f, k = pool["taus"]["a"], pool["taus"]["freq"], pool["k"]
    put("rule_a_cutoff_old", NO_TAU if tau_a is None else (A_PAIR if a_old is None else None), lambda: a_old >= tau_a)
    put("rule_a_cutoff_new", NO_TAU if tau_a is None else (A_PAIR if a_new is None else None), lambda: a_new >= tau_a)
    put("rule_freq_cutoff_old", NO_TAU if tau_f is None else None, lambda: c_old / k >= tau_f)
    put("rule_freq_cutoff_new", NO_TAU if tau_f is None else None, lambda: c_new / k >= tau_f)
    return out


def pair_indicators(item: dict, pairs: list[dict], settings: dict,
                    b_rates: dict | None = None) -> tuple[np.ndarray, tuple[str, ...], list[dict]]:
    """``(matrix [pairs, columns] of 0.0 / 1.0 / NaN, the column names, the availability report)`` of the replace
    rules on ``pairs`` of ``item`` (any pairs of the contract, not only zip_pairs). ``b_rates`` is {candidate id: B
    selection rate or None}, or None when the view has no complete B run. The report has one line per column
    ({name, group, produced, state, n_rows, n_unavailable, reason}). Only indicators are returned: no score,
    difference or count, and no policy output. Refused: what contract.check_item and check_pairs refuse,
    a missing setting, a B rate outside 0 .. 1."""
    check_settings(settings)
    contract.check_item(item)
    contract.check_pairs(pairs, item)
    rates = _check_rates(b_rates)
    grouped = groups(settings)
    columns = tuple(n for members in grouped.values() for n in members)
    contract.check_feature_names(columns)
    by_id = {c["candidate_id"]: c for c in item["candidates"]}
    slot_id = {i["slot"]: i["candidate_id"] for i in item["incumbents"]}
    pool = _pool(item, settings)
    matrix = np.full((len(pairs), len(columns)), np.nan, dtype=np.float64)
    reasons = {n: Counter() for n in columns}
    for r, p in enumerate(pairs):
        cells = _cells(by_id[slot_id[p["incumbent_slot"]]], by_id[p["candidate_id"]], pool, settings, rates)
        for c, name in enumerate(columns):
            decision, reason = cells[name]
            if reason:
                reasons[name][reason] += 1
            else:
                matrix[r, c] = float(decision)
    report = []
    for group, members in grouped.items():
        for name in members:
            n_bad = sum(reasons[name].values())
            no_view = group == "b3_b_rules" and rates is None
            state = contract.UNAVAILABLE if no_view or (len(pairs) > 0 and n_bad == len(pairs)) else contract.MEASURED
            report.append({"name": name, "group": group, "produced": True, "state": state, "n_rows": len(pairs),
                           "n_unavailable": n_bad, "reason": B_VIEW if no_view else "; ".join(sorted(reasons[name]))})
    return matrix, columns, report
