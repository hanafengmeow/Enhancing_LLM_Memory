"""The label rules of plan v3 (docs/discussions/caa/plan_v3.md 1.3-1.5): recall level from the open
answer, multiple-choice outcome from the four orders (a paper without exactly N_ORDERS distinct team
orders is ``incomplete`` and, unless it is recalled (R2 = guard), excluded), the groups, and the three checks: the floor check (the plain
and the tightened rule both label every paper; the floor bin's pass rate says which to prefer), the
known-positive check and the letter-mass check. The second draw (1.4 (iii)): for the papers that also
have the team_b orders, the plain outcome under the other three false lists and the agreement of the
pass label between the draws (``pass_agree``, ``strong_both``, ``group_both``; Cohen's kappa in the
``second_draw`` check). Thresholds: config/base.yaml -> label (every key of RULE_KEYS; a missing one stops
the run)."""

from __future__ import annotations

import math
from collections import Counter

import pandas as pd

from ...authorship.questions.mc4 import LETTERS4
from ...common.config import ConfigError, load_config
from .results import (
    CONTROL, EXCLUDED, FAIL, GUARD, INCOMPLETE, N_ORDERS, PASS, PASS_AGREE, PASSING, SECOND_DRAW_COLUMNS, STRONG, TARGET,
    TIGHT, UNCERTAIN,
)

# The thresholds base.yaml -> label must hold (plan v3 1.3-1.5); ``tightened`` is a block of TIGHTENED_KEYS.
RULE_KEYS = ("pass_min_orders", "strong_orders", "uncertain_orders", "tightened", "floor_bin", "floor_max_pass_rate",
             "letter_mass_min", "low_mass_max_share", "known_positive_min_pass_rate", "recall_failure_threshold")
TIGHTENED_KEYS = ("min_orders", "min_p_true")

MC_SUMMARY_KEYS = ("mc_team_a", "mc_team_p_true", "mc_team_p_min", "mc_team_margin", "mc_team_consistent_wrong",
                   "mc_team_mass_min", "mc_n_orders", "mc_n_low_mass", "mc_orders_complete")
# What build_labels keeps of the second draw's orders (NaN / 0 / False without them): its a, p_true,
# number of orders, of orders below letter_mass_min, and completeness; apply_rules turns them into
# SECOND_DRAW_COLUMNS (and the low-mass count into checks.letter_mass_other_kinds).
SECOND_DRAW_INPUTS = ("mc_team_b_a", "mc_team_b_p_true", "mc_team_b_n_orders", "mc_team_b_n_low_mass", "mc_team_b_complete")
# The letter-mass share of the other kinds asked (reported only; checks_passed reads the team kind's alone):
# kind -> (its column of orders, its column of low-mass orders), both filled by build_labels.
OTHER_KIND_MASS = {"team_b": ("mc_team_b_n_orders", "mc_team_b_n_low_mass"),
                   "coauthor": ("mc_coauthor_n_orders", "mc_coauthor_n_low_mass")}


def load_rules() -> dict:
    """The thresholds of base.yaml -> label (RULE_KEYS, ``tightened`` with TIGHTENED_KEYS); a missing
    section or key is a ConfigError, never a silent default."""
    own = load_config().get("label")
    if not isinstance(own, dict):
        raise ConfigError("config/base.yaml has no 'label' section (the thresholds of plan v3 sections 1.3-1.5)")
    missing = [k for k in RULE_KEYS if k not in own]
    missing += [f"tightened.{k}" for k in TIGHTENED_KEYS if k not in (own.get("tightened") or {})]
    if missing:
        raise ConfigError(f"config/base.yaml -> label lacks {missing}")
    return {k: (dict(own[k]) if k == "tightened" else own[k]) for k in RULE_KEYS}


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
        return {k: float(v) for k, v in p.items() if k in LETTERS4}
    return dict(zip(LETTERS4, map(float, p)))         # a list in A-D order


def orders_complete(rows: list[dict]) -> bool:
    """True if the rows are exactly N_ORDERS orders with N_ORDERS distinct ``order_index`` values (fewer,
    more, a duplicate or a missing index: the paper gets no outcome)."""
    idx = [r.get("order_index") for r in rows]
    return len(idx) == N_ORDERS and None not in idx and len(set(idx)) == N_ORDERS


def mc_team_summary(rows: list[dict], letter_mass_min: float) -> dict:
    """The four orders of one paper -> a (orders won with enough letter mass), p_true, p_min, margin,
    consistent_wrong (the same false team chosen in at least 3 orders), mass_min, the counts of
    orders and of orders whose letter mass is below the minimum, and whether the orders are complete
    (``orders_complete``). An order without probabilities counts as not won and is left out of the means."""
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
        if chosen in LETTERS4 and order:
            team = order[LETTERS4.index(chosen)]          # the stored option shown as that letter
            if team != 0:
                chosen_false[team] += 1
    mean = lambda xs: float(sum(xs) / len(xs)) if xs else math.nan  # noqa: E731
    return {"mc_team_a": a, "mc_team_p_true": mean(p_true), "mc_team_p_min": min(p_true) if p_true else math.nan,
            "mc_team_margin": mean(margins),
            "mc_team_consistent_wrong": bool(chosen_false and max(chosen_false.values()) >= 3),
            "mc_team_mass_min": min(masses) if masses else math.nan,
            "mc_n_orders": len(rows), "mc_n_low_mass": n_low, "mc_orders_complete": orders_complete(rows)}


def outcome(a: int, p_true: float, rules: dict, tightened: bool = False, complete: bool = True) -> str:
    """strong / pass / uncertain / fail from a (and p_true under the tightened rule); ``incomplete``
    when the paper's orders are not complete, whatever a is.

    Plain rule: strong a = 4, pass a >= 3, uncertain a = 2, fail a <= 1. Tightened rule (the second
    label of every paper; preferred when the floor check fails): a pass needs a >= tightened.min_orders
    and p_true >= tightened.min_p_true (so every pass is strong); a = 2 or 3, or a = 4 with a low
    p_true, is uncertain; fail stays a <= 1."""
    if not complete:
        return INCOMPLETE
    min_orders = rules["tightened"]["min_orders"] if tightened else rules["pass_min_orders"]
    min_p = rules["tightened"]["min_p_true"] if tightened else None
    if a >= min_orders and (min_p is None or (not math.isnan(p_true) and p_true >= min_p)):
        return STRONG if a >= rules["strong_orders"] else PASS
    return UNCERTAIN if a >= rules["uncertain_orders"] else FAIL


# ── groups (1.5) ────────────────────────────────────────────────────────────

def group(level: str, mc_outcome: str) -> str:
    """guard = R2 (the open answer alone decides it: a guard paper needs no multiple choice, so an
    incomplete one is still guard); target = R0/R1 and pass; control = R0/R1 and fail; excluded = R0/R1
    and uncertain or incomplete."""
    if level == "R2":
        return GUARD
    if mc_outcome == INCOMPLETE:
        return EXCLUDED
    if mc_outcome in PASSING:
        return TARGET
    return EXCLUDED if mc_outcome == UNCERTAIN else CONTROL


def pass_rate(outcomes: pd.Series) -> float:
    """The share of passing outcomes among the complete ones (incomplete papers have no outcome and
    are left out of every rate); NaN without complete papers."""
    complete = outcomes[outcomes != INCOMPLETE]
    return float(complete.isin(PASSING).mean()) if len(complete) else math.nan


def _none_if_nan(x: float):
    return None if math.isnan(x) else x


# ── the second draw (1.4 (iii)) ─────────────────────────────────────────────

def second_draw_summary(rows: list[dict], letter_mass_min: float) -> dict:
    """SECOND_DRAW_INPUTS of one paper from its team_b orders (``mc_team_summary`` on them): a and p_true
    NaN, 0 orders (0 low-mass) and not complete when the paper has no second draw."""
    if not rows:
        return {"mc_team_b_a": math.nan, "mc_team_b_p_true": math.nan, "mc_team_b_n_orders": 0, "mc_team_b_n_low_mass": 0,
                "mc_team_b_complete": False}
    s = mc_team_summary(rows, letter_mass_min)
    return {"mc_team_b_a": s["mc_team_a"], "mc_team_b_p_true": s["mc_team_p_true"], "mc_team_b_n_orders": s["mc_n_orders"],
            "mc_team_b_n_low_mass": s["mc_n_low_mass"], "mc_team_b_complete": s["mc_orders_complete"]}


def other_kinds_mass(df: pd.DataFrame, rules: dict) -> dict:
    """The letter-mass share of the team_b and coauthor orders (``checks.letter_mass_other_kinds``): per kind,
    its orders, the share below letter_mass_min and whether that share is above low_mass_max_share
    (``over_max``; None without orders). Reported only: a model that stops answering with a letter on these
    kinds makes their outcomes (second draw, knows_full_list) suspect, but checks_passed stays the team kind's."""
    out = {}
    for kind, (n_col, low_col) in OTHER_KIND_MASS.items():
        n = int(df[n_col].sum()) if n_col in df else 0
        share = float(df[low_col].sum() / n) if n and low_col in df else math.nan
        out[kind] = {"n_orders": n, "low_mass_share": _none_if_nan(share), "max_share": rules["low_mass_max_share"],
                     "over_max": None if math.isnan(share) else bool(share > rules["low_mass_max_share"])}
    return out


def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    """Cohen's kappa of two binary labels of the same papers: (observed agreement - chance agreement) /
    (1 - chance agreement), the chance agreement from each label's own rate. NaN without papers, or when
    both labels are constant (chance agreement 1)."""
    n = len(a)
    if n == 0:
        return math.nan
    po = sum(bool(x) == bool(y) for x, y in zip(a, b)) / n
    pa, pb = sum(map(bool, a)) / n, sum(map(bool, b)) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return math.nan if pe == 1 else (po - pe) / (1 - pe)


def second_draw_labels(df: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """SECOND_DRAW_COLUMNS for a table with the plain labels (mc_team_outcome, group, recall_level) and
    SECOND_DRAW_INPUTS (all NaN without them): ``mc_team_b_outcome`` by the plain rule on the second
    draw's a and p_true (``incomplete`` without its four orders; NaN without a second draw);
    ``pass_agree`` = both / one / neither (pass under both draws, under one, under neither) where both
    outcomes are complete, else NaN; ``strong_both`` = a = 4 under both draws (strong under both), NaN
    likewise; ``group_both`` = the plain group when the draws agree on the pass (both or neither), guard
    for a recalled paper whatever the draws say, excluded when the draws disagree, NaN without a
    comparison. The group of a paper stays the first draw's."""
    df = df.copy()
    if "mc_team_b_a" not in df:
        for c in SECOND_DRAW_COLUMNS:
            df[c] = math.nan
        return df
    has = df["mc_team_b_a"].notna()
    complete_b = df["mc_team_b_complete"].astype(bool) if "mc_team_b_complete" in df else has
    df["mc_team_b_a"] = df["mc_team_b_a"].astype("Int64")
    df["mc_team_b_outcome"] = [outcome(int(a), float(p), rules, complete=bool(c)) if h else math.nan
                               for a, p, c, h in zip(df["mc_team_b_a"], df["mc_team_b_p_true"], complete_b, has)]
    compared = has & complete_b & (df["mc_team_outcome"] != INCOMPLETE)
    pass_a, pass_b = df["mc_team_outcome"].isin(PASSING), df["mc_team_b_outcome"].isin(PASSING)
    both, neither = PASS_AGREE[0], PASS_AGREE[2]
    df["pass_agree"] = [(both if a and b else neither if not a and not b else PASS_AGREE[1]) if c else math.nan
                        for a, b, c in zip(pass_a, pass_b, compared)]
    df["strong_both"] = [bool(a == STRONG and b == STRONG) if c else math.nan
                         for a, b, c in zip(df["mc_team_outcome"], df["mc_team_b_outcome"], compared)]
    df["group_both"] = [(g if ag != PASS_AGREE[1] else GUARD if lv == "R2" else EXCLUDED) if c else math.nan
                        for g, ag, lv, c in zip(df["group"], df["pass_agree"], df["recall_level"], compared)]
    return df


def second_draw_stats(df: pd.DataFrame) -> dict:
    """The agreement of the pass label between the draws over the papers of ``df`` (the ``second_draw``
    check of run.json; per bin in bin_table.csv): papers with a second draw, papers compared (both
    outcomes complete), the counts per ``pass_agree`` value, the share that agree (both or neither),
    Cohen's kappa of the pass label, and the share strong under both. Rates are None without papers."""
    has = df["mc_team_b_a"].notna() if "mc_team_b_a" in df else pd.Series(False, index=df.index)
    agree = df["pass_agree"] if "pass_agree" in df else pd.Series(math.nan, index=df.index)
    c = df[agree.notna()]
    counts = {f"n_{v}": int((c["pass_agree"] == v).sum()) for v in PASS_AGREE}
    pass_a, pass_b = c["mc_team_outcome"].isin(PASSING), c["mc_team_b_outcome"].isin(PASSING)
    n = len(c)
    return {"n_second_draw": int(has.sum()), "n_compared": n, **counts,
            "pass_agree_rate": (counts["n_both"] + counts["n_neither"]) / n if n else None,
            "pass_kappa": _none_if_nan(cohen_kappa(list(pass_a), list(pass_b))),
            "strong_both_share": float(c["strong_both"].astype(bool).mean()) if n else None}


def apply_rules(df: pd.DataFrame, rules: dict) -> tuple[pd.DataFrame, dict]:
    """Outcome and group for a table with recall_level, citation_bin, mc_team_a, mc_team_p_true,
    mc_orders_complete, mc_n_orders and mc_n_low_mass.

    Every paper gets both labels: ``mc_team_outcome`` and ``group`` by the plain rule, and
    ``mc_team_outcome_tight`` and ``group_tight`` by the tightened rule; nothing is relabelled. Floor
    check: the pass rate of the floor bin (papers almost never recalled) is recorded, and ``exceeded``
    says whether it is above ``floor_max_pass_rate`` (then the tightened labels are the ones to prefer).
    Known-positive check: the share of guard papers (R2, complete) that pass under the plain rule must
    reach ``known_positive_min_pass_rate``. Letter-mass check: the share of orders whose letter mass is
    below ``letter_mass_min`` must stay at or below ``low_mass_max_share``. A failed check is reported
    (the question or the letter reading is suspect), the run still completes, and run.json's
    ``checks_passed`` (report.py) is false. Second draw: with SECOND_DRAW_INPUTS in the table, the
    SECOND_DRAW_COLUMNS are added (``second_draw_labels``) and ``checks.second_draw`` holds the overall
    agreement (``second_draw_stats``; no threshold, reported only). Coauthor kind: the COAUTHOR_COLUMNS and
    ``checks.coauthor`` (coauthor.py; reported only). The letter-mass share of the team_b and coauthor
    orders: ``checks.letter_mass_other_kinds`` (``other_kinds_mass``; reported only). Returns the table (the
    label columns added) and the ``checks`` block of run.json."""
    df = df.copy()
    complete = df["mc_orders_complete"].astype(bool) if "mc_orders_complete" in df else pd.Series(True, index=df.index)

    def label(tightened):
        return [outcome(int(a), float(p), rules, tightened, bool(c))
                for a, p, c in zip(df["mc_team_a"], df["mc_team_p_true"], complete)]

    for suffix, tightened in (("", False), (TIGHT, True)):
        df[f"mc_team_outcome{suffix}"] = label(tightened)
        df[f"group{suffix}"] = [group(lv, oc) for lv, oc in zip(df["recall_level"], df[f"mc_team_outcome{suffix}"])]
    floor = df[df["citation_bin"] == rules["floor_bin"]]
    floor_rate = pass_rate(floor["mc_team_outcome"])
    guard = df[(df["recall_level"] == "R2") & complete]
    kp_rate = pass_rate(guard["mc_team_outcome"])
    n_orders = int(df["mc_n_orders"].sum()) if "mc_n_orders" in df else 0
    low_share = float(df["mc_n_low_mass"].sum() / n_orders) if n_orders else math.nan
    checks = {
        "floor": {"bin": rules["floor_bin"], "n": int(len(floor)), "pass_rate": _none_if_nan(floor_rate),
                  "max_pass_rate": rules["floor_max_pass_rate"],
                  "exceeded": None if math.isnan(floor_rate) else bool(floor_rate > rules["floor_max_pass_rate"]),
                  "pass_rate_tight": _none_if_nan(pass_rate(floor[f"mc_team_outcome{TIGHT}"]))},
        "known_positive": {"n_guard": int(len(guard)), "pass_rate": _none_if_nan(kp_rate),
                           "min_pass_rate": rules["known_positive_min_pass_rate"],
                           "passed": None if math.isnan(kp_rate) else bool(kp_rate >= rules["known_positive_min_pass_rate"])},
        "letter_mass": {"n_orders": n_orders, "low_mass_share": _none_if_nan(low_share),
                        "max_share": rules["low_mass_max_share"],
                        "passed": None if math.isnan(low_share) else bool(low_share <= rules["low_mass_max_share"])},
        "incomplete": {"n": int((~complete).sum())},
        "letter_mass_other_kinds": other_kinds_mass(df, rules),
    }
    df = second_draw_labels(df, rules)
    checks["second_draw"] = second_draw_stats(df)
    from .coauthor import coauthor_floor, coauthor_labels, coauthor_stats   # coauthor.py builds on this module
    df = coauthor_labels(df, rules)
    checks["coauthor"] = {**coauthor_stats(df), "floor": coauthor_floor(df, rules)}
    return df, checks
