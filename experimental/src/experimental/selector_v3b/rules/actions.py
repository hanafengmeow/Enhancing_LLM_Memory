"""B3: the historical add and delete rules as 0/1 indicators. They change the action space (the answer gains or loses
a name), so each has its own table with its own key and is compared apart; neither is ever a column of the replace
matrix (indicators.py).

Source: the inventory's history_1218/INDEX.md, "RGR full CPU replay, 2026-12-18" (rendered in English): "Paper
add0/6 append, independently, at most one new name: the most frequent one with frequency >= 2 and A above the level;
delete0/6 delete, independently, an original name with frequency 1 and A below minus the level."

    add<level>      one row per pool candidate that is no incumbent (key: the item key + candidate_id); 1 for at most
                    one row: among those with frequency >= add_min_frequency and A > level, the most frequent (ties:
                    the earlier option)
    delete<level>   one row per incumbent that is in the pool (key: the item key + incumbent_slot); 1 when its
                    frequency == delete_frequency and its A < -level

Worked example (fixtures p-basic; levels 0 and 6, add_min_frequency 2, delete_frequency 1): the new names A. Lee
(frequency 3, A 0.5), Dee Roe (4, 2.5), Eve Fox (1, -1.0), Fay Orr (2, 3.0) -> add0 marks Dee Roe, add6 nobody. The
incumbents Ann Lee (5, 1.5), Bob Kay (1, -2.0) -> delete0 marks Bob Kay, delete6 nobody (-2.0 is not below -6); the
third incumbent Cy Poe is not in the pool: no row, counted in the report (n_unmatched_slots).

Unavailable, never 0: when a new name frequent enough to be added has no A, which name the rule would add is unknown
and the item's whole add table is NaN (the A of a rarer name is not read); a delete row whose incumbent has no A is
NaN. The levels and frequencies are historical controls (settings b3), not values to tune. Not exactly reconstructed
(no replay code in the inventory): the tie-break among equally frequent new names (the earlier option here).
"""

from __future__ import annotations

import numpy as np

from .. import contract
from . import indicators as rules

ADD_REQUIRED = ("add_levels", "add_min_frequency")
DELETE_REQUIRED = ("delete_levels", "delete_frequency")
NO_A_ADD = "a_score missing for a new name frequent enough to be added: the added name is unknown"
NO_A_DELETE = "a_score missing for the incumbent"


def add_names(settings: dict) -> tuple[str, ...]:
    return tuple(rules.expand("rule_add{add_levels}", settings))


def delete_names(settings: dict) -> tuple[str, ...]:
    return tuple(rules.expand("rule_delete{delete_levels}", settings))


def historical_controls(settings: dict) -> list[str]:
    """Every add and delete column: their levels are historical controls."""
    rules.check_settings(settings, ADD_REQUIRED + DELETE_REQUIRED)
    return [*add_names(settings), *delete_names(settings)]


def _report(names: tuple[str, ...], action: str, matrix: np.ndarray, reason: str, **extra) -> list[dict]:
    out = []
    for c, name in enumerate(names):
        n_bad = int(np.isnan(matrix[:, c]).sum())
        state = contract.UNAVAILABLE if len(matrix) and n_bad == len(matrix) else contract.MEASURED
        out.append({"name": name, "action": action, "state": state, "n_rows": len(matrix), "n_unavailable": n_bad,
                    "reason": reason if n_bad else "", **extra})
    return out


def add_indicators(item: dict, settings: dict) -> tuple[list[dict], np.ndarray, tuple[str, ...], list[dict]]:
    """``(keys, matrix [rows, levels] of 0.0 / 1.0 / NaN, column names, report)`` of the add rule: one row per
    candidate of the pool that is no incumbent, in pool order (module docstring)."""
    rules.check_settings(settings, ADD_REQUIRED)
    contract.check_item(item)
    names = add_names(settings)
    contract.check_feature_names(names)
    held = {i["candidate_id"] for i in item["incumbents"] if i["candidate_id"] is not None}
    news = [c for c in item["candidates"] if c["candidate_id"] not in held]
    view = {k: item[k] for k in contract.ITEM_KEY}
    keys = [{**view, "candidate_id": c["candidate_id"]} for c in news]
    frequent = [(place, c) for place, c in enumerate(news) if c["frequency"] >= settings["add_min_frequency"]]
    if any(c["a_score"] is None for _, c in frequent):
        matrix = np.full((len(news), len(names)), np.nan, dtype=np.float64)
        return keys, matrix, names, _report(names, "add", matrix, NO_A_ADD)
    matrix = np.zeros((len(news), len(names)), dtype=np.float64)
    for column, level in enumerate(settings["add_levels"]):
        passing = [(place, c) for place, c in frequent if c["a_score"] > level]
        if passing:
            place, _ = min(passing, key=lambda pc: (-pc[1]["frequency"], pc[0]))
            matrix[place, column] = 1.0
    return keys, matrix, names, _report(names, "add", matrix, NO_A_ADD)


def delete_indicators(item: dict, settings: dict) -> tuple[list[dict], np.ndarray, tuple[str, ...], list[dict]]:
    """``(keys, matrix [rows, levels] of 0.0 / 1.0 / NaN, column names, report)`` of the delete rule: one row per
    incumbent that is in the pool, in slot order; the incumbents that are not are counted in the report
    (n_unmatched_slots), never dropped silently (module docstring)."""
    rules.check_settings(settings, DELETE_REQUIRED)
    contract.check_item(item)
    names = delete_names(settings)
    contract.check_feature_names(names)
    by_id = {c["candidate_id"]: c for c in item["candidates"]}
    matched = [i for i in item["incumbents"] if i["candidate_id"] is not None]
    view = {k: item[k] for k in contract.ITEM_KEY}
    keys = [{**view, "incumbent_slot": i["slot"]} for i in matched]
    matrix = np.full((len(matched), len(names)), np.nan, dtype=np.float64)
    for row, incumbent in enumerate(matched):
        old = by_id[incumbent["candidate_id"]]
        if old["a_score"] is None:
            continue
        once = old["frequency"] == settings["delete_frequency"]
        matrix[row] = [float(once and old["a_score"] < -level) for level in settings["delete_levels"]]
    return keys, matrix, names, _report(names, "delete", matrix, NO_A_DELETE,
                                        n_unmatched_slots=len(item["incumbents"]) - len(matched))
