"""The label rules of plan v3 (docs/discussions/caa/plan_v3.md 1.3-1.5): recall level from the open
answer, multiple-choice outcome from the four orders, the floor check that may tighten the pass rule,
the groups, and the known-positive check. Thresholds: config/base.yaml -> label (defaults below)."""

from __future__ import annotations

import math
from collections import Counter

import pandas as pd

from ...common.config import load_config
from .results import CONTROL, EXCLUDED, GUARD, PASSING, TARGET

LETTERS = "ABCD"

# The thresholds, as base.yaml -> label will hold them; used when that section does not exist yet.
DEFAULT_RULES = {
    "pass_min_orders": 3, "strong_orders": 4, "uncertain_orders": 2,
    "tightened": {"min_orders": 4, "min_p_true": 0.5},
    "floor_bin": "0-2", "floor_max_pass_rate": 0.10,
    "letter_mass_min": 0.5, "known_positive_min_pass_rate": 0.90,
    "recall_failure_threshold": 0.5,
}

MC_SUMMARY_KEYS = ("mc_team_a", "mc_team_p_true", "mc_team_p_min", "mc_team_margin", "mc_team_consistent_wrong",
                   "mc_team_mass_min", "mc_n_orders", "mc_n_low_mass")


def load_rules() -> dict:
    """base.yaml -> label over the defaults (the ``tightened`` block merged too)."""
    own = dict(load_config().get("label") or {})
    rules = {**DEFAULT_RULES, **own}
    rules["tightened"] = {**DEFAULT_RULES["tightened"], **(own.get("tightened") or {})}
    return rules


# ── recall level (1.3) ──────────────────────────────────────────────────────

def recall_level(m, hr2, threshold: float = 0.5) -> str:
    """R0: no true author named; R1: some, but HR2 above the threshold; R2: HR2 at or below it."""
    if m is None or (isinstance(m, float) and math.isnan(m)) or int(m) == 0:
        return "R0"
    return "R1" if float(hr2) > threshold else "R2"


# ── multiple choice (1.4) ───────────────────────────────────────────────────

def _probs(row: dict) -> dict[str, float] | None:
    p = row.get("probs")
    if p is None:
        return None
    if isinstance(p, dict):
        return {k: float(v) for k, v in p.items() if k in LETTERS}
    return dict(zip(LETTERS, map(float, p)))          # a list in A-D order


def mc_team_summary(rows: list[dict], letter_mass_min: float) -> dict:
    """The four orders of one paper -> a (orders won with enough letter mass), p_true, p_min, margin,
    consistent_wrong (the same false team chosen in at least 3 orders), mass_min, and the counts of
    orders and of orders whose letter mass is below the minimum. An order without probabilities
    counts as not won and is left out of the means."""
    a, p_true, margins, masses, chosen_false, n_low = 0, [], [], [], Counter(), 0
    for r in rows:
        p = _probs(r)
        if not p:
            continue
        true = r["correct_label"]
        mass = float(r["mass"]) if r.get("mass") is not None else sum(p.values())
        best_false = max(v for k, v in p.items() if k != true)
        low = mass < letter_mass_min
        n_low += int(low)
        a += int(p[true] > best_false and not low)
        p_true.append(p[true])
        margins.append(p[true] - best_false)
        masses.append(mass)
        chosen, order = r.get("chosen"), r.get("order")
        if chosen in LETTERS and order:
            team = order[LETTERS.index(chosen)]           # the stored option shown as that letter
            if team != 0:
                chosen_false[team] += 1
    mean = lambda xs: float(sum(xs) / len(xs)) if xs else math.nan  # noqa: E731
    return {"mc_team_a": a, "mc_team_p_true": mean(p_true), "mc_team_p_min": min(p_true) if p_true else math.nan,
            "mc_team_margin": mean(margins),
            "mc_team_consistent_wrong": bool(chosen_false and max(chosen_false.values()) >= 3),
            "mc_team_mass_min": min(masses) if masses else math.nan,
            "mc_n_orders": len(rows), "mc_n_low_mass": n_low}


def outcome(a: int, p_true: float, rules: dict, tightened: bool = False) -> str:
    """strong / pass / uncertain / fail from a (and p_true under the tightened rule).

    Plain rule: strong a = 4, pass a >= 3, uncertain a = 2, fail a <= 1. Tightened rule (after the
    floor check): a pass needs a >= tightened.min_orders and p_true >= tightened.min_p_true (so every
    pass is strong); a = 2 or 3, or a = 4 with a low p_true, is uncertain; fail stays a <= 1."""
    min_orders = rules["tightened"]["min_orders"] if tightened else rules["pass_min_orders"]
    min_p = rules["tightened"]["min_p_true"] if tightened else None
    if a >= min_orders and (min_p is None or (not math.isnan(p_true) and p_true >= min_p)):
        return "strong" if a >= rules["strong_orders"] else "pass"
    return "uncertain" if a >= rules["uncertain_orders"] else "fail"


# ── groups (1.5) ────────────────────────────────────────────────────────────

def group(level: str, mc_outcome: str) -> str:
    """guard = R2; target = R0/R1 and pass; control = R0/R1 and fail; excluded = uncertain."""
    if level == "R2":
        return GUARD
    if mc_outcome in PASSING:
        return TARGET
    return EXCLUDED if mc_outcome == "uncertain" else CONTROL


def _pass_rate(df: pd.DataFrame) -> float:
    return float(df["mc_team_outcome"].isin(PASSING).mean()) if len(df) else math.nan


def apply_rules(df: pd.DataFrame, rules: dict) -> tuple[pd.DataFrame, dict]:
    """Outcome and group for a table with recall_level, citation_bin, mc_team_a and mc_team_p_true.

    Floor check: if the pass rate of the floor bin (papers almost never recalled) is above
    ``floor_max_pass_rate``, every paper is relabelled with the tightened rule. Known-positive check:
    the share of guard papers (R2) that pass must reach ``known_positive_min_pass_rate``; a lower
    share is reported (the question or the letter reading is suspect), the run still completes.
    Returns the table (columns mc_team_outcome, group added) and the ``checks`` block of run.json."""
    df = df.copy()

    def label(tightened):
        return [outcome(int(a), float(p), rules, tightened) for a, p in zip(df["mc_team_a"], df["mc_team_p_true"])]

    df["mc_team_outcome"] = label(False)
    floor = df[df["citation_bin"] == rules["floor_bin"]]
    floor_rate = _pass_rate(floor)
    tightened = bool(not math.isnan(floor_rate) and floor_rate > rules["floor_max_pass_rate"])
    if tightened:
        df["mc_team_outcome"] = label(True)
    df["group"] = [group(lv, oc) for lv, oc in zip(df["recall_level"], df["mc_team_outcome"])]
    guard = df[df["recall_level"] == "R2"]
    kp_rate = _pass_rate(guard)
    checks = {
        "floor": {"bin": rules["floor_bin"], "n": int(len(floor)), "pass_rate": None if math.isnan(floor_rate) else floor_rate,
                  "max_pass_rate": rules["floor_max_pass_rate"], "tightened": tightened,
                  "rule_applied": "tightened" if tightened else "plain"},
        "known_positive": {"n_guard": int(len(guard)), "pass_rate": None if math.isnan(kp_rate) else kp_rate,
                           "min_pass_rate": rules["known_positive_min_pass_rate"],
                           "passed": None if math.isnan(kp_rate) else bool(kp_rate >= rules["known_positive_min_pass_rate"])},
    }
    return df, checks
