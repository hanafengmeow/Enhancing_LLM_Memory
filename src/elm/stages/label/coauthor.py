"""The coauthor kind as a refinement of the label (plan v3, section 1.4): a target paper that also passes the
coauthor question (three wrong lists that each differ from the true list in one real co-author of the first
author, data/prepared/mc_coauthor.jsonl) is marked ``knows_full_list``: the model tells the true list from
lists that differ in one real colleague, not only from other teams. The mark never changes a group.

    coauthor_summary(rows)  COAUTHOR_INPUTS of one paper from its coauthor orders (rules.mc_team_summary)
    coauthor_labels(df)     COAUTHOR_COLUMNS: the outcome and the mark under both rules (plain and tightened)
    coauthor_stats(df)      the counts and rates of the ``coauthor`` check and of bin_table.csv
    coauthor_floor(df)      the floor bin's coauthor pass rates (reported like the team kind's floor check)

The coauthor outcome uses exactly the team kind's rules (rules.outcome, base.yaml -> label), so the two kinds
compare under either rule on the papers that have both. Worked example: a target paper (R0, team kind passed)
whose coauthor orders are won 3 times out of 4 gets mc_coauthor_outcome = pass and knows_full_list = True (under
the tightened rule, which needs a = 4, its mc_coauthor_outcome_tight is uncertain); with 1 win of 4 it gets fail and False; without a
coauthor item (a single-author paper) both stay empty.
"""

from __future__ import annotations

import math

import pandas as pd

from .results import COAUTHOR_COLUMNS, INCOMPLETE, PASSING, TARGET, TIGHT
from .rules import mc_team_summary, outcome, pass_rate

COAUTHOR_INPUTS = ("mc_coauthor_a", "mc_coauthor_p_true", "mc_coauthor_n_orders", "mc_coauthor_n_low_mass",
                   "mc_coauthor_complete")


def coauthor_summary(rows: list[dict], letter_mass_min: float) -> dict:
    """COAUTHOR_INPUTS of one paper: a (orders won with enough letter mass) and p_true of its coauthor orders,
    their number, the number below letter_mass_min (rules.other_kinds_mass) and completeness; NaN, 0 orders and
    not complete when the paper has no coauthor item."""
    if not rows:
        return {"mc_coauthor_a": math.nan, "mc_coauthor_p_true": math.nan, "mc_coauthor_n_orders": 0,
                "mc_coauthor_n_low_mass": 0, "mc_coauthor_complete": False}
    s = mc_team_summary(rows, letter_mass_min)
    return {"mc_coauthor_a": s["mc_team_a"], "mc_coauthor_p_true": s["mc_team_p_true"],
            "mc_coauthor_n_orders": s["mc_n_orders"], "mc_coauthor_n_low_mass": s["mc_n_low_mass"],
            "mc_coauthor_complete": s["mc_orders_complete"]}


def coauthor_labels(df: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """COAUTHOR_COLUMNS for a table with both groups (``group``, ``group_tight``) and COAUTHOR_INPUTS (all NaN
    without them), under both rules, like the team kind: ``mc_coauthor_outcome`` by the plain rule and
    ``mc_coauthor_outcome_tight`` by the tightened one (``incomplete`` without exactly 4 distinct orders; NaN
    without an item); ``knows_full_list`` = True for a target paper (plain group) whose plain coauthor outcome
    passes (strong or pass), False for a target paper whose complete outcome does not, NaN otherwise;
    ``knows_full_list_tight`` the same with the tightened group and outcome."""
    df = df.copy()
    if "mc_coauthor_a" not in df:
        for c in COAUTHOR_COLUMNS:
            df[c] = math.nan
        return df
    has = df["mc_coauthor_a"].notna()
    complete = df["mc_coauthor_complete"].astype(bool) if "mc_coauthor_complete" in df else has
    df["mc_coauthor_a"] = df["mc_coauthor_a"].astype("Int64")
    for suffix, tightened in (("", False), (TIGHT, True)):
        oc = f"mc_coauthor_outcome{suffix}"
        df[oc] = [outcome(int(a), float(p), rules, tightened, bool(c)) if h else math.nan
                  for a, p, c, h in zip(df["mc_coauthor_a"], df["mc_coauthor_p_true"], complete, has)]
        grp = df[f"group{suffix}"] if f"group{suffix}" in df else df["group"]
        judged = (grp == TARGET) & has & (df[oc] != INCOMPLETE)
        df[f"knows_full_list{suffix}"] = [bool(o in PASSING) if j else math.nan for o, j in zip(df[oc], judged)]
    return df


def coauthor_stats(df: pd.DataFrame) -> dict:
    """Over the papers of ``df``: papers with a coauthor item, the pass rate of the complete ones under both
    rules, the target papers judged and how many of them know the full list (plain rule; also the count under
    the tightened rule). Rates are None without papers."""
    def col(name):
        return df[name] if name in df else pd.Series(math.nan, index=df.index)
    has = df["mc_coauthor_a"].notna() if "mc_coauthor_a" in df else pd.Series(False, index=df.index)
    rate, rate_t = pass_rate(col("mc_coauthor_outcome")[has]), pass_rate(col(f"mc_coauthor_outcome{TIGHT}")[has])
    known, known_t = col("knows_full_list"), col(f"knows_full_list{TIGHT}")
    n_judged, n_true = int(known.notna().sum()), int(known[known.notna()].astype(bool).sum())
    return {"n_coauthor_items": int(has.sum()), "coauthor_pass_rate": None if math.isnan(rate) else rate,
            f"coauthor_pass_rate{TIGHT}": None if math.isnan(rate_t) else rate_t,
            "n_targets_judged": n_judged, "n_knows_full_list": n_true,
            "knows_full_list_share": n_true / n_judged if n_judged else None,
            f"n_knows_full_list{TIGHT}": int(known_t[known_t.notna()].astype(bool).sum())}


def coauthor_floor(df: pd.DataFrame, rules: dict) -> dict:
    """The floor check of the team kind, reported for the coauthor kind: the pass rate of the floor bin's papers
    with a coauthor item under both rules, and whether the plain one is above floor_max_pass_rate (reported only;
    the coauthor kind decides no label)."""
    floor = df[(df["citation_bin"] == rules["floor_bin"]) & df["mc_coauthor_a"].notna()] if "mc_coauthor_a" in df else df.iloc[:0]
    rate = pass_rate(floor["mc_coauthor_outcome"]) if len(floor) else math.nan
    rate_t = pass_rate(floor[f"mc_coauthor_outcome{TIGHT}"]) if len(floor) else math.nan
    return {"bin": rules["floor_bin"], "n": int(len(floor)), "pass_rate": None if math.isnan(rate) else rate,
            "pass_rate_tight": None if math.isnan(rate_t) else rate_t, "max_pass_rate": rules["floor_max_pass_rate"],
            "exceeded": None if math.isnan(rate) else bool(rate > rules["floor_max_pass_rate"])}
