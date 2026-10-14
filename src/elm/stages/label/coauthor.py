"""The coauthor kind as a refinement of the label (plan v3, section 1.4): a target paper that also passes the
coauthor question (three wrong lists that each differ from the true list in one real co-author of the first
author, data/prepared/mc_coauthor.jsonl) is marked ``knows_full_list``: the model tells the true list from
lists that differ in one real colleague, not only from other teams. The mark never changes a group.

    coauthor_summary(rows)  COAUTHOR_INPUTS of one paper from its coauthor orders (rules.mc_team_summary)
    coauthor_labels(df)     COAUTHOR_COLUMNS: the plain-rule outcome and the mark
    coauthor_stats(df)      the counts and rates of the ``coauthor`` check and of bin_table.csv

Worked example: a target paper (R0, team kind passed) whose coauthor orders are won 3 times out of 4 gets
mc_coauthor_outcome = pass and knows_full_list = True; with 1 win of 4 it gets fail and False; without a
coauthor item (a single-author paper) both stay empty.
"""

from __future__ import annotations

import math

import pandas as pd

from .results import COAUTHOR_COLUMNS, INCOMPLETE, PASSING, TARGET
from .rules import mc_team_summary, outcome, pass_rate

COAUTHOR_INPUTS = ("mc_coauthor_a", "mc_coauthor_p_true", "mc_coauthor_n_orders", "mc_coauthor_complete")


def coauthor_summary(rows: list[dict], letter_mass_min: float) -> dict:
    """COAUTHOR_INPUTS of one paper: a (orders won with enough letter mass) and p_true of its coauthor orders,
    their number and completeness; NaN, 0 orders and not complete when the paper has no coauthor item."""
    if not rows:
        return {"mc_coauthor_a": math.nan, "mc_coauthor_p_true": math.nan, "mc_coauthor_n_orders": 0,
                "mc_coauthor_complete": False}
    s = mc_team_summary(rows, letter_mass_min)
    return {"mc_coauthor_a": s["mc_team_a"], "mc_coauthor_p_true": s["mc_team_p_true"],
            "mc_coauthor_n_orders": s["mc_n_orders"], "mc_coauthor_complete": s["mc_orders_complete"]}


def coauthor_labels(df: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """COAUTHOR_COLUMNS for a table with the plain labels (group) and COAUTHOR_INPUTS (all NaN without them):
    ``mc_coauthor_outcome`` by the plain rule (``incomplete`` without exactly 4 distinct orders; NaN without
    an item); ``knows_full_list`` = True for a target paper whose coauthor outcome passes (strong or pass),
    False for a target paper whose complete coauthor outcome does not, NaN otherwise."""
    df = df.copy()
    if "mc_coauthor_a" not in df:
        for c in COAUTHOR_COLUMNS:
            df[c] = math.nan
        return df
    has = df["mc_coauthor_a"].notna()
    complete = df["mc_coauthor_complete"].astype(bool) if "mc_coauthor_complete" in df else has
    df["mc_coauthor_a"] = df["mc_coauthor_a"].astype("Int64")
    df["mc_coauthor_outcome"] = [outcome(int(a), float(p), rules, complete=bool(c)) if h else math.nan
                                 for a, p, c, h in zip(df["mc_coauthor_a"], df["mc_coauthor_p_true"], complete, has)]
    judged = (df["group"] == TARGET) & has & (df["mc_coauthor_outcome"] != INCOMPLETE)
    df["knows_full_list"] = [bool(oc in PASSING) if j else math.nan for oc, j in zip(df["mc_coauthor_outcome"], judged)]
    return df


def coauthor_stats(df: pd.DataFrame) -> dict:
    """Over the papers of ``df``: papers with a coauthor item, the pass rate of the complete ones, the
    target papers judged and how many of them know the full list (and the share). Rates are None without papers."""
    has = df["mc_coauthor_a"].notna() if "mc_coauthor_a" in df else pd.Series(False, index=df.index)
    oc = df["mc_coauthor_outcome"] if "mc_coauthor_outcome" in df else pd.Series(math.nan, index=df.index)
    known = df["knows_full_list"] if "knows_full_list" in df else pd.Series(math.nan, index=df.index)
    judged = known.notna()
    rate = pass_rate(oc[has])
    n_judged, n_true = int(judged.sum()), int(known[judged].astype(bool).sum())
    return {"n_coauthor_items": int(has.sum()), "coauthor_pass_rate": None if math.isnan(rate) else rate,
            "n_targets_judged": n_judged, "n_knows_full_list": n_true,
            "knows_full_list_share": n_true / n_judged if n_judged else None}
