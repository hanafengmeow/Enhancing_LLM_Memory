"""One paper's row from its scored answers (results.PAPER_COLUMNS): each measure as the mean over the paper's answers
on each side (the method: one answer an order of its question; the baseline: its one greedy answer), and the paper
gained or lost.

    mean            precision has no value for an answer without names: it is the mean over the answers that have one,
                    and no value when none has
    gained, lost    with base_any and method_any, the shares of each side's answers that name a true author:
                    gained = (1 - base_any) x method_any, lost = base_any x (1 - method_any). With one baseline answer
                    and 4 orders: a paper whose greedy answer names no true author and whose method names one in 3 of
                    4 orders counts 0.75 gained; summed over papers, the expected number gained when each is asked once
"""

from __future__ import annotations

from .answers import METRICS, NO_VALUE
from .results import SIDES


def mean_metrics(scored: list[dict]) -> dict:
    """The mean of every measure of METRICS over the answers ``scored`` (answers.score_answer); NO_VALUE where no
    answer has a value. No answers at all is refused."""
    if not scored:
        raise ValueError("a paper without an answer on one side")
    out = {}
    for x in METRICS:
        values = [s[x] for s in scored if s[x] is not NO_VALUE]
        out[x] = sum(values) / len(values) if values else NO_VALUE
    return out


def paper_row(paper: dict, baseline: list[dict], method: list[dict], orders: int, reader: dict) -> dict:
    """The row of one paper. ``paper``: its ids, part, group, citation bin and author block; ``baseline``, ``method``:
    each side's scored answers; ``orders``: the orders of its question that were read (0: not asked); ``reader``:
    ``{"read", "rule_agrees", "cut_before_final"}``, how many of the method's answers a reader's label chose, how many
    of those the last-paragraph rule would have chosen too, how many were marked cut before the final answer."""
    means = dict(zip(SIDES, (mean_metrics(baseline), mean_metrics(method))))
    base_any, method_any = means["baseline"]["any"], means["method"]["any"]
    return {"paper_id": paper["paper_id"], "part": paper["part"], "group": paper["group"], "citation_bin": paper["citation_bin"],
            "block_id": paper["block_id"], "orders": orders, "baseline_answers": len(baseline), "method_answers": len(method),
            **{f"{side}_{x}": means[side][x] for side in SIDES for x in METRICS},
            "gained": (1 - base_any) * method_any, "lost": base_any * (1 - method_any),
            "method_read": reader["read"], "method_rule_agrees": reader["rule_agrees"],
            "method_cut_before_final": reader["cut_before_final"]}
