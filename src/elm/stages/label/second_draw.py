"""The second draw of the false lists (plan_v3.md 1.4 (iii)): for the sampled papers that also have the team_b
orders (three other false lists, the same rule, the same 4 orders), the plain outcome under them and how far the
pass label agrees between the two draws. A model that prefers one of the four teams for a reason unrelated to the
truth passes both draws with probability about 1/16, so the agreement (Cohen's kappa per bin) says how much of
the pass label such preferences explain. Reported only: the group of a paper stays the first draw's ``group``.

    second_draw_summary(rows)   SECOND_DRAW_INPUTS of one paper from its team_b orders (rules.kind_summary)
    second_draw_labels(df)      SECOND_DRAW_COLUMNS: the outcome, pass_agree, strong_both, group_both
    second_draw_stats(df)       the counts, the agreement rate, kappa and strong_both share (run.json, bin_table.csv)

``group_both`` is symmetric (user, 2026-10-14, audit LAB-M5): a stable known paper passes under both draws, a stable
unknown one fails (a <= 1) under both, a recalled paper (R2) stays recalled, and anything else is notsure. Worked
example: a R0 paper that fails the first draw (a = 1, group unknown) and is uncertain under the second (a = 2)
is notsure, and so is the paper uncertain first and failing second; both used to differ (unknown vs notsure).
"""

from __future__ import annotations

import math

import pandas as pd

from .results import (FAIL, INCOMPLETE, KNOWN, NOTSURE, PASS_AGREE, PASSING, R2, RECALLED, SECOND_DRAW_COLUMNS, STRONG,
                      UNKNOWN)
from .rules import kind_summary, outcome

# What the pipeline keeps of a paper's team_b orders (rules.kind_summary; NaN / 0 / False without them): its a,
# p_true, number of orders, of orders below letter_mass_min (rules.other_kinds_mass), and completeness.
SECOND_DRAW_INPUTS = ("mc_team_b_a", "mc_team_b_p_true", "mc_team_b_n_orders", "mc_team_b_n_low_mass", "mc_team_b_complete")


def second_draw_summary(rows: list[dict], letter_mass_min: float) -> dict:
    """SECOND_DRAW_INPUTS of one paper from its team_b orders: a and p_true NaN, 0 orders (0 low-mass) and not
    complete when the paper has no second draw."""
    return kind_summary(rows, letter_mass_min, SECOND_DRAW_INPUTS)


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


def group_both(level: str, first: str, second: str) -> str:
    """The group that needs the same verdict under both draws: recalled for a recalled paper (R2) whatever the
    draws say; known when both outcomes pass (strong or pass); unknown when both fail (a <= 1); notsure
    otherwise (a disagreement, or an uncertain outcome under either draw)."""
    if level == R2:
        return RECALLED
    if first in PASSING and second in PASSING:
        return KNOWN
    return UNKNOWN if first == FAIL and second == FAIL else NOTSURE


def second_draw_labels(df: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """SECOND_DRAW_COLUMNS for a table with the plain labels (mc_team_outcome, group, recall_level) and
    SECOND_DRAW_INPUTS (all NaN without them): ``mc_team_b_outcome`` by the plain rule on the second
    draw's a and p_true (``incomplete`` without its four orders; NaN without a second draw);
    ``pass_agree`` = both / one / neither (pass under both draws, under one, under neither) where both
    outcomes are complete, else NaN; ``strong_both`` = a = 4 under both draws (strong under both), NaN
    likewise; ``group_both`` (``group_both``, the symmetric rule) where both outcomes are complete, else NaN.
    The group of a paper stays the first draw's."""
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
    both, one, neither = PASS_AGREE
    df["pass_agree"] = [(both if a and b else neither if not a and not b else one) if c else math.nan
                        for a, b, c in zip(pass_a, pass_b, compared)]
    df["strong_both"] = [bool(a == STRONG and b == STRONG) if c else math.nan
                         for a, b, c in zip(df["mc_team_outcome"], df["mc_team_b_outcome"], compared)]
    df["group_both"] = [group_both(lv, a, b) if c else math.nan
                        for lv, a, b, c in zip(df["recall_level"], df["mc_team_outcome"], df["mc_team_b_outcome"], compared)]
    return df


def second_draw_stats(df: pd.DataFrame) -> dict:
    """The agreement of the pass label between the draws over the papers of ``df`` (the ``second_draw``
    check of run.json; per bin in bin_table.csv): papers with a second draw, papers compared (both
    outcomes complete), the counts per ``pass_agree`` value, the share that agree (both or neither),
    Cohen's kappa of the pass label, and the share strong under both. Rates are None without papers."""
    has = df["mc_team_b_a"].notna() if "mc_team_b_a" in df else pd.Series(False, index=df.index)
    c = df[df["pass_agree"].notna()] if "pass_agree" in df else df.iloc[:0].assign(pass_agree=None, mc_team_b_outcome=None)
    counts = {f"n_{v}": int((c["pass_agree"] == v).sum()) for v in PASS_AGREE}
    n = len(c)
    kappa = cohen_kappa(list(c["mc_team_outcome"].isin(PASSING)), list(c["mc_team_b_outcome"].isin(PASSING)))
    return {"n_second_draw": int(has.sum()), "n_compared": n, **counts,
            "pass_agree_rate": (counts["n_both"] + counts["n_neither"]) / n if n else None,
            "pass_kappa": None if math.isnan(kappa) else kappa,
            "strong_both_share": float(c["strong_both"].astype(bool).mean()) if n else None}
