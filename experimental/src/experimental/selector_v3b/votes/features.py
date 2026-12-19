"""Stage B2, the votes as pair features (design note 2026-12-18_selector_v3_inputs.md, B2).

    pair_vote_features  per pair (old = the incumbent, new = the challenger): the b_ columns of a vote table
                        (tables.vote_table), every one NaN when the votes are unavailable
    paired_views        the identical rows without and with the vote columns

GROUPS keeps the correlated transformations of one reading in one group, so a comparison can add or drop a group as
a whole. Worked example: old Ann Lee (6 of 6 votes), new A. Lee (0 of 6), A scores 1.5 and 0.5 -> b_old_rate 1.0,
b_new_rate 0.0, b_rate_diff -1.0, b_agree_sign_with_a 1.0 (the votes and A both say keep), b_interval_overlap 0.0.
With no complete B cell for the model and K the whole row is NaN and the report says unavailable.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import rankdata

from .. import contract

GROUPS = {          # correlated transformations of one reading stay in one group
    "b2_raw": ("b_old_votes", "b_new_votes", "b_appearances", "b_old_rate", "b_new_rate", "b_old_measured",
               "b_new_measured", "b_old_abstained", "b_new_abstained"),   # neither flag: no window could be read
    "b2_relative": ("b_rate_diff", "b_old_margin_to_best", "b_new_margin_to_best", "b_old_rate_rank_pct",
                    "b_new_rate_rank_pct"),
    "b2_alternate_denominator": ("b_old_alt_voting_rate", "b_new_alt_voting_rate", "b_alt_voting_rate_diff"),
    "b2_agreement_with_a": ("b_agree_sign_with_a", "b_both_favor_new", "b_pool_rank_corr_with_a"),
    "b2_position": ("b_old_pick_position_mean", "b_new_pick_position_mean", "b_old_pick_rank_mean",
                    "b_new_pick_rank_mean"),
    "b2_uncertainty": ("b_old_rate_low", "b_old_rate_high", "b_new_rate_low", "b_new_rate_high", "b_interval_overlap",
                       "b_interval_gap"),
}
FEATURE_NAMES = tuple(n for group in GROUPS.values() for n in group)


def _nan(value) -> float:
    return math.nan if value is None else float(value)


def _position_mean(row: dict) -> float:
    """The mean display position of a candidate's picks on 0 .. 1 (0: shown first); NaN without a pick or for m 1."""
    picks, m = row["position_picks"], len(row["position_picks"])
    if m < 2 or not sum(picks):
        return math.nan
    return sum(j * c for j, c in enumerate(picks)) / sum(picks) / (m - 1)


def _pool_context(item: dict, table: list[dict]) -> dict:
    """The table's rows by candidate id, checked against the item's pool (every candidate once, the same text), and
    the pool-level readings: the best rate, each rate's rank percentile, the rank correlation of rate and A."""
    by_id: dict = {}
    for t in table:
        view = (t["item_id"], t["k"], t["model"] if t["model"] is not None else item["model"])
        if view != (item["item_id"], item["k"], item["model"]):
            raise contract.ContractError(f"item {item['item_id']!r} (K {item['k']}, {item['model']}): the votes are "
                                         f"of another view (paper {t['item_id']!r}, K {t['k']}, {t['model']})")
        if t["candidate_id"] in by_id:
            raise contract.ContractError(f"item {item['item_id']!r}: candidate {t['candidate_id']} twice in its votes")
        by_id[t["candidate_id"]] = t
    cands = item["candidates"]
    joined = contract.exact_join([c["candidate_id"] for c in cands], by_id, f"item {item['item_id']!r} votes")
    bad = [c["candidate_id"] for c, t in zip(cands, joined) if c["text"] != t["text"]]
    if bad or len(by_id) != len(cands):
        raise contract.ContractError(f"item {item['item_id']!r}: the votes are another pool's (text differs for "
                                     f"candidates {bad}; {len(by_id)} voted, {len(cands)} in the pool)")
    rates, a = [t["b_rate"] for t in joined], [c.get("a_score") for c in cands]
    n = len(cands)
    pct = (rankdata(rates) - 1) / (n - 1) if n > 1 else np.full(n, 0.5)
    corr = math.nan                               # undefined: a missing A, one candidate, or a constant side
    if n > 1 and all(v is not None for v in a):
        ra, rb = rankdata(a), rankdata(rates)
        if ra.std() > 0 and rb.std() > 0:
            corr = float(np.corrcoef(rb, ra)[0, 1])
    return {"by_id": by_id, "best": max(rates, default=math.nan), "corr": corr,
            "pct": {c["candidate_id"]: float(p) for c, p in zip(cands, pct)},
            "a": {c["candidate_id"]: c.get("a_score") for c in cands}}


def pair_vote_features(item: dict, pairs: list[dict], table: list[dict] | None) -> tuple[np.ndarray, tuple, dict]:
    """``(X, FEATURE_NAMES, report)``: one float row per pair, in the pairs' order. ``table`` is the item's
    vote_table, or None when its model and K have no complete B cell: then every column is NaN (never zero, never
    imputed) and the report says unavailable. A NaN under available votes is an undefined reading (no A readout, no
    pick, no voting window, m 1), counted per column in ``report["undefined"]``. Refused: pairs check_pairs
    refuses, a table that is not the item's pool."""
    contract.check_item(item)
    contract.check_pairs(pairs, item)
    shape = (len(pairs), len(FEATURE_NAMES))
    if table is None:
        return np.full(shape, np.nan), FEATURE_NAMES, {
            "availability": contract.UNAVAILABLE, "model_checked": False, "n_pairs": len(pairs),
            "n_unavailable": len(pairs), "n_no_valid_reply_old": 0, "n_no_valid_reply_new": 0,
            "n_abstained_old": 0, "n_abstained_new": 0, "undefined": {}}
    ctx = _pool_context(item, table)
    slot_id = {i["slot"]: i["candidate_id"] for i in item["incumbents"]}
    out, states = [], []
    for p in pairs:
        old_id, new_id = slot_id[p["incumbent_slot"]], p["candidate_id"]
        old, new = ctx["by_id"][old_id], ctx["by_id"][new_id]
        diff = new["b_rate"] - old["b_rate"]
        a_old, a_new = ctx["a"][old_id], ctx["a"][new_id]
        a_diff = math.nan if a_old is None or a_new is None else a_new - a_old
        row = {
            "b_old_votes": old["b_votes"], "b_new_votes": new["b_votes"], "b_appearances": old["b_appearances"],
            "b_old_rate": old["b_rate"], "b_new_rate": new["b_rate"],
            "b_old_measured": old["state"] == contract.MEASURED, "b_new_measured": new["state"] == contract.MEASURED,
            "b_old_abstained": old["state"] == contract.ABSTAINED,
            "b_new_abstained": new["state"] == contract.ABSTAINED,
            "b_rate_diff": diff, "b_old_margin_to_best": old["b_rate"] - ctx["best"],
            "b_new_margin_to_best": new["b_rate"] - ctx["best"],
            "b_old_rate_rank_pct": ctx["pct"][old_id], "b_new_rate_rank_pct": ctx["pct"][new_id],
            "b_old_alt_voting_rate": _nan(old["alt_voting_rate"]),
            "b_new_alt_voting_rate": _nan(new["alt_voting_rate"]),
            "b_alt_voting_rate_diff": _nan(new["alt_voting_rate"]) - _nan(old["alt_voting_rate"]),
            "b_agree_sign_with_a": math.nan if math.isnan(a_diff) else float(np.sign(diff) * np.sign(a_diff)),
            "b_both_favor_new": math.nan if math.isnan(a_diff) else float(diff > 0 and a_diff > 0),
            "b_pool_rank_corr_with_a": ctx["corr"],
            "b_old_pick_position_mean": _position_mean(old), "b_new_pick_position_mean": _position_mean(new),
            "b_old_pick_rank_mean": _nan(old["pick_rank_mean"]), "b_new_pick_rank_mean": _nan(new["pick_rank_mean"]),
            "b_old_rate_low": old["b_rate_low"], "b_old_rate_high": old["b_rate_high"],
            "b_new_rate_low": new["b_rate_low"], "b_new_rate_high": new["b_rate_high"],
            "b_interval_overlap": new["b_rate_low"] <= old["b_rate_high"] and old["b_rate_low"] <= new["b_rate_high"],
            "b_interval_gap": new["b_rate_low"] - old["b_rate_high"],
        }
        out.append([float(row[name]) for name in FEATURE_NAMES])
        states.append((old["state"], new["state"]))
    X = np.asarray(out, dtype=np.float64).reshape(shape)
    undefined = {name: int(np.isnan(X[:, j]).sum()) for j, name in enumerate(FEATURE_NAMES) if np.isnan(X[:, j]).any()}
    return X, FEATURE_NAMES, {
        "availability": contract.MEASURED, "n_pairs": len(pairs), "n_unavailable": 0,
        "model_checked": bool(table) and all(t["model"] is not None for t in table),   # False: the table named none
        "n_abstained_old": sum(s[0] == contract.ABSTAINED for s in states),
        "n_abstained_new": sum(s[1] == contract.ABSTAINED for s in states),
        "n_no_valid_reply_old": sum(s[0] not in (contract.MEASURED, contract.ABSTAINED) for s in states),
        "n_no_valid_reply_new": sum(s[1] not in (contract.MEASURED, contract.ABSTAINED) for s in states),
        "undefined": undefined}


def b_rates(table: list[dict] | None) -> dict | None:
    """``{candidate id: rate}`` for the historical B rules (rules/indicators.py): the parser's rate of every
    candidate, votes over all m windows that showed it, so a name shown and never picked has the rate 0 (a NO_MATCH
    window is an exposure, and so is a window that could not be read: the parser keeps both in its denominator, and
    the historical rules read this rate). None for a view without a vote table. The state says which zero it is
    (b_states; in the matrix the flags b_*_measured and b_*_abstained, neither set when no window could be read)."""
    return None if table is None else {t["candidate_id"]: t["b_rate"] for t in table}


def b_states(table: list[dict] | None) -> dict | None:
    """``{candidate id: state}`` (measured, abstained, no_valid_reply); None for a view without a vote table."""
    return None if table is None else {t["candidate_id"]: t["state"] for t in table}


def paired_views(base_pairs: list[dict], base_x: np.ndarray, base_names, vote_pairs: list[dict],
                 vote_x: np.ndarray, vote_names) -> dict:
    """``{"keys", "without": (X, names), "with": (X, names)}``: the identical rows without and with the vote
    columns. Refused: pair keys that differ between the two sides (order included) or repeat, a matrix whose rows
    or columns are not its pairs and names, a feature name held on both sides or forbidden."""
    keys = [contract.pair_key(p) for p in base_pairs]
    if keys != [contract.pair_key(p) for p in vote_pairs] or len(set(keys)) != len(keys):
        raise contract.ContractError("the rows with and without votes are not the same ordered, distinct pair keys")
    base_names, vote_names = tuple(base_names), tuple(vote_names)
    for x, names, what in ((base_x, base_names, "base"), (vote_x, vote_names, "vote")):
        if x.shape != (len(keys), len(names)):
            raise contract.ContractError(f"the {what} matrix is {x.shape}, its pairs and names give "
                                         f"{(len(keys), len(names))}")
    contract.check_feature_names(base_names + vote_names)
    return {"keys": keys, "without": (base_x, base_names),
            "with": (np.hstack([base_x, vote_x]), base_names + vote_names)}
