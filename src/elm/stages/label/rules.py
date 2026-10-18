"""The label rules of plan v3 (docs/discussions/caa/plan_v3.md 1.3-1.5) for the team kind: the recall level from
the open answer, the multiple-choice outcome from the four orders (a paper without exactly N_ORDERS distinct team
orders is ``incomplete`` and, unless it is recalled (R2), notsure), the groups under the plain and the
tightened rule, and the checks of run.json: the floor check, the known-positive check, the letter-mass check (and
the letter mass of the other kinds, reported only) and the incomplete papers. The second draw (second_draw.py)
and the coauthor kind (coauthor.py) build on ``kind_summary`` and ``outcome`` here. Thresholds: config/base.yaml ->
label (every key of RULE_KEYS; a missing or unknown one stops the run).

The readers of model output here take nothing on trust: a letter probability, a letter mass or an order index
that is missing or not finite never counts (``_finite``), and a tie of the highest letter probability is no choice
(it neither wins an order for the true list nor names a false team for ``consistent_wrong``)."""

from __future__ import annotations

import math
from collections import Counter

import pandas as pd

from ...authorship.questions.mc4 import LETTERS4
from ...common.config import ConfigError, check_keys, load_config
from ..prepare.results import KIND_COAUTHOR, KIND_TEAM_B, N_ORDERS
from .results import (
    FAIL, INCOMPLETE, KNOWN, NOTSURE, PASS, PASSING, R0, R1, R2, RECALLED, STRONG, TIGHT, UNCERTAIN, UNKNOWN,
)

# The thresholds base.yaml -> label must hold (plan v3 1.3-1.5); ``tightened`` is a block of TIGHTENED_KEYS.
RULE_KEYS = ("pass_min_orders", "strong_orders", "uncertain_orders", "tightened", "floor_bin", "floor_max_pass_rate",
             "letter_mass_min", "low_mass_max_share", "known_positive_min_pass_rate", "recall_failure_threshold")
TIGHTENED_KEYS = ("min_orders", "min_p_true")
# What another kind keeps of ``mc_team_summary`` (``kind_summary``, under its own column names): a, p_true, the
# number of orders, of orders below letter_mass_min, and completeness.
KIND_SUMMARY_KEYS = ("mc_team_a", "mc_team_p_true", "mc_n_orders", "mc_n_low_mass", "mc_orders_complete")
# The letter-mass share of the other kinds asked (reported only; checks_passed reads the team kind's alone):
# kind -> (its column of orders, its column of low-mass orders), both filled by kind_summary.
OTHER_KIND_MASS = {KIND_TEAM_B: ("mc_team_b_n_orders", "mc_team_b_n_low_mass"),
                   KIND_COAUTHOR: ("mc_coauthor_n_orders", "mc_coauthor_n_low_mass")}


def load_rules() -> dict:
    """The thresholds of base.yaml -> label (RULE_KEYS, ``tightened`` with TIGHTENED_KEYS); a missing section or
    key, an unknown key (a misspelt one would be ignored) and a ``floor_bin`` that is not a citation bin of
    prepare.bins (the floor check would find no paper and never fail) are a ConfigError, never a silent default."""
    cfg = load_config()
    own = cfg.get("label")
    if not isinstance(own, dict):
        raise ConfigError("config/base.yaml has no 'label' section (the thresholds of plan v3 sections 1.3-1.5)")
    check_keys(own, RULE_KEYS, "config/base.yaml -> label")
    check_keys(own.get("tightened"), TIGHTENED_KEYS, "config/base.yaml -> label.tightened")
    missing = [k for k in RULE_KEYS if k not in own]
    missing += [f"tightened.{k}" for k in TIGHTENED_KEYS if k not in (own.get("tightened") or {})]
    if missing:
        raise ConfigError(f"config/base.yaml -> label lacks {missing}")
    if own["floor_bin"] not in cfg["prepare"]["bins"]:
        raise ConfigError(f"config/base.yaml -> label.floor_bin {own['floor_bin']!r} is not a citation bin of "
                          f"prepare.bins {cfg['prepare']['bins']}: the floor check would find no paper")
    return {k: (dict(own[k]) if k == "tightened" else own[k]) for k in RULE_KEYS}


def _finite(x) -> float | None:
    """``x`` as a float when it is a finite number; None for None, NaN, an infinity or anything else."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _none_if_nan(x: float):
    return None if math.isnan(x) else x


# ── recall level (1.3) ──────────────────────────────────────────────────────

def recall_level(m, hr2, threshold: float) -> str:
    """R0: no true author named (m = 0, or no m); R1: some, but HR2 above ``threshold``; R2: HR2 at or below it.
    An answer that names true authors (m >= 1) without a finite HR2 is refused (ValueError): HR2 = (h + u) /
    (m + h + u) always exists then, so the row is broken, and comparing NaN with the threshold would make it R2."""
    named = _finite(m)
    if named is None or int(named) == 0:
        return R0
    h = _finite(hr2)
    if h is None:
        raise ValueError(f"the open answer names {m} true authors but its HR2 is {hr2!r}: a recall level needs both")
    return R1 if h > threshold else R2


# ── multiple choice (1.4) ───────────────────────────────────────────────────

def _probs(row: dict) -> dict[str, float] | None:
    """The four letters' probabilities of one order (a dict by letter, or a list in A-D order); None when the
    row has none, or when one of the four is missing or not finite: such an order is no answer."""
    p = row.get("probs")
    if isinstance(p, dict):
        values = {k: _finite(p.get(k)) for k in LETTERS4}
    elif isinstance(p, (list, tuple)) and len(p) == len(LETTERS4):
        values = {k: _finite(v) for k, v in zip(LETTERS4, p)}
    else:
        return None
    return None if None in values.values() else values


def orders_complete(rows: list[dict]) -> bool:
    """True if the rows are exactly N_ORDERS orders with N_ORDERS distinct, finite ``order_index`` values (fewer,
    more, a repeated, a missing or a NaN index: the paper gets no outcome)."""
    idx = [_finite(r.get("order_index")) for r in rows]
    return len(idx) == N_ORDERS and None not in idx and len(set(idx)) == N_ORDERS


def mc_team_summary(rows: list[dict], letter_mass_min: float) -> dict:
    """The orders of one paper -> a (orders won: the true letter's probability above every false letter's AND
    the order's letter mass at least ``letter_mass_min``), p_true, p_min, margin, consistent_wrong (the same false
    team chosen in at least 3 orders), mass_min, the orders whose highest probability is tied (``mc_team_n_ties``),
    the number of orders, of orders below the letter mass, and completeness (``orders_complete``).

    Every reading is checked: an order without four finite probabilities (or without a true letter A-D) is no
    answer (not won, left out of
    the means and of mass_min, counted as a low-mass order); a missing or NaN letter mass never counts as
    enough (the order is not won, counts as low mass and is left out of mass_min); a tie of the highest
    probability is no choice: the true letter tied with a false one is not won (like any tie in ``a``), and a
    tied order names no false team for consistent_wrong (bf16 letter probabilities can be exactly equal, and
    taking the first letter, as the stored ``chosen`` does, would add a letter-order bias)."""
    a, n_low, n_ties = 0, 0, 0
    p_true, margins, masses, chosen_false = [], [], [], Counter()
    for r in rows:
        p = _probs(r) if r.get("correct_label") in LETTERS4 else None     # no true letter: no answer either
        mass = _finite(r.get("mass")) if p is not None else None
        low = mass is None or mass < letter_mass_min
        n_low += int(low)
        if p is None:
            continue
        if mass is not None:
            masses.append(mass)
        true = r["correct_label"]
        best_false = max(v for k, v in p.items() if k != true)
        a += int(p[true] > best_false and not low)
        p_true.append(p[true])
        margins.append(p[true] - best_false)
        top = max(p.values())
        leaders = [k for k, v in p.items() if v == top]
        n_ties += int(len(leaders) > 1)
        order = r.get("order")
        if len(leaders) == 1 and isinstance(order, (list, tuple)) and len(order) == len(LETTERS4):
            team = order[LETTERS4.index(leaders[0])]          # the stored option shown as that letter
            if team != 0:
                chosen_false[team] += 1
    mean = lambda xs: float(sum(xs) / len(xs)) if xs else math.nan  # noqa: E731
    return {"mc_team_a": a, "mc_team_p_true": mean(p_true), "mc_team_p_min": min(p_true) if p_true else math.nan,
            "mc_team_margin": mean(margins),
            "mc_team_consistent_wrong": bool(chosen_false and max(chosen_false.values()) >= 3),
            "mc_team_mass_min": min(masses) if masses else math.nan, "mc_team_n_ties": n_ties,
            "mc_n_orders": len(rows), "mc_n_low_mass": n_low, "mc_orders_complete": orders_complete(rows)}


def kind_summary(rows: list[dict], letter_mass_min: float, names: tuple) -> dict:
    """What another kind (the second draw, the coauthor kind) keeps of its orders' ``mc_team_summary``
    (KIND_SUMMARY_KEYS), under that kind's column ``names``: NaN a and p_true, 0 orders (0 low-mass) and not
    complete when the paper has no orders of the kind."""
    if not rows:
        return dict(zip(names, (math.nan, math.nan, 0, 0, False)))
    s = mc_team_summary(rows, letter_mass_min)
    return dict(zip(names, (s[k] for k in KIND_SUMMARY_KEYS)))


def outcome(a: int, p_true: float, rules: dict, tightened: bool = False, complete: bool = True) -> str:
    """strong / pass / uncertain / fail from a (and p_true under the tightened rule); ``incomplete``
    when the paper's orders are not complete, whatever a is.

    Plain rule: strong a = 4, pass a >= 3, uncertain a = 2, fail a <= 1. Tightened rule (the second
    label of every paper; the split takes it when the floor check fails): a pass needs a >= tightened.min_orders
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
    """recalled = R2 (the open answer alone decides it: a recalled paper needs no multiple choice, so an
    incomplete one is still recalled); known = R0/R1 and pass; unknown = R0/R1 and fail; notsure = R0/R1
    and uncertain or incomplete."""
    if level == R2:
        return RECALLED
    if mc_outcome == INCOMPLETE:
        return NOTSURE
    if mc_outcome in PASSING:
        return KNOWN
    return NOTSURE if mc_outcome == UNCERTAIN else UNKNOWN


def pass_rate(outcomes: pd.Series) -> float:
    """The share of passing outcomes among the complete ones (incomplete papers have no outcome and
    are left out of every rate); NaN without complete papers."""
    complete = outcomes[outcomes != INCOMPLETE]
    return float(complete.isin(PASSING).mean()) if len(complete) else math.nan


# ── checks ──────────────────────────────────────────────────────────────────

def floor_check(df: pd.DataFrame, rules: dict) -> dict:
    """The floor check (plan v3 1.4 and 9b) of a labelled table: the pass rate of the floor bin's papers under the
    plain and the tightened rule, and whether each is above ``floor_max_pass_rate`` (``exceeded``,
    ``exceeded_tight``; None without complete floor papers). The split reads them: with ``exceeded`` it refuses
    ``--group-column group`` and with ``exceeded_tight`` ``--group-column group_tight``, unless told otherwise.
    Also the same two rates over the floor bin's R0/R1 papers only (``pass_rate_not_recalled``; a recalled R2 paper
    passes for a reason, its memory, so it can only inflate the rate that bounds the passes of cues and chance);
    reported, ``exceeded`` stays the plan's rate over every floor paper."""
    floor = df[df["citation_bin"] == rules["floor_bin"]]
    unrecalled = floor[floor["recall_level"].isin([R0, R1])]

    def above(rate: float):
        return None if math.isnan(rate) else bool(rate > rules["floor_max_pass_rate"])
    rate, rate_t = pass_rate(floor["mc_team_outcome"]), pass_rate(floor[f"mc_team_outcome{TIGHT}"])
    return {"bin": rules["floor_bin"], "n": int(len(floor)), "pass_rate": _none_if_nan(rate),
            "max_pass_rate": rules["floor_max_pass_rate"], "exceeded": above(rate),
            "pass_rate_tight": _none_if_nan(rate_t), "exceeded_tight": above(rate_t),
            "n_not_recalled": int(len(unrecalled)),
            "pass_rate_not_recalled": _none_if_nan(pass_rate(unrecalled["mc_team_outcome"])),
            "pass_rate_not_recalled_tight": _none_if_nan(pass_rate(unrecalled[f"mc_team_outcome{TIGHT}"]))}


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


def apply_rules(df: pd.DataFrame, rules: dict) -> tuple[pd.DataFrame, dict]:
    """Outcome and group of the team kind for a table with recall_level, citation_bin, mc_team_a, mc_team_p_true,
    mc_orders_complete, mc_n_orders and mc_n_low_mass.

    Every paper gets both labels: ``mc_team_outcome`` and ``group`` by the plain rule, and
    ``mc_team_outcome_tight`` and ``group_tight`` by the tightened rule; nothing is relabelled. The checks:
    the floor check (``floor_check``); the known-positive check (the share of recalled papers, R2 and complete,
    that pass under the plain rule must reach ``known_positive_min_pass_rate``); the letter-mass check (the
    share of orders whose letter mass is below ``letter_mass_min`` must stay at or below ``low_mass_max_share``);
    the incomplete papers; the letter mass of the other kinds (``other_kinds_mass``, reported only). A failed
    check is reported (the question or the letter reading is suspect), the run still completes, and run.json's
    ``checks_passed`` (report.py) is false. The second draw and the coauthor kind are added by the pipeline
    (second_draw.py, coauthor.py). Returns the table (the label columns added) and the ``checks`` block."""
    df = df.copy()
    complete = df["mc_orders_complete"].astype(bool) if "mc_orders_complete" in df else pd.Series(True, index=df.index)

    def label(tightened):
        return [outcome(int(a), float(p), rules, tightened, bool(c))
                for a, p, c in zip(df["mc_team_a"], df["mc_team_p_true"], complete)]

    for suffix, tightened in (("", False), (TIGHT, True)):
        df[f"mc_team_outcome{suffix}"] = label(tightened)
        df[f"group{suffix}"] = [group(lv, oc) for lv, oc in zip(df["recall_level"], df[f"mc_team_outcome{suffix}"])]
    recalled = df[(df["recall_level"] == R2) & complete]
    kp_rate = pass_rate(recalled["mc_team_outcome"])
    n_orders = int(df["mc_n_orders"].sum()) if "mc_n_orders" in df else 0
    low_share = float(df["mc_n_low_mass"].sum() / n_orders) if n_orders else math.nan
    checks = {
        "floor": floor_check(df, rules),
        "known_positive": {f"n_{RECALLED}": int(len(recalled)), "pass_rate": _none_if_nan(kp_rate),
                           "min_pass_rate": rules["known_positive_min_pass_rate"],
                           "passed": None if math.isnan(kp_rate) else bool(kp_rate >= rules["known_positive_min_pass_rate"])},
        "letter_mass": {"n_orders": n_orders, "low_mass_share": _none_if_nan(low_share),
                        "max_share": rules["low_mass_max_share"],
                        "passed": None if math.isnan(low_share) else bool(low_share <= rules["low_mass_max_share"])},
        "incomplete": {"n": int((~complete).sum())},
        "letter_mass_other_kinds": other_kinds_mass(df, rules),
    }
    return df, checks
