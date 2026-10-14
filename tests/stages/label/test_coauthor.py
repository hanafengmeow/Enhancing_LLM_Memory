"""The coauthor kind as a refinement of the label (elm.stages.label.coauthor): the plain outcome on the
coauthor orders and the knows_full_list mark of the target papers; papers without an item stay empty."""

import math

import pandas as pd

from elm.stages.label.coauthor import coauthor_labels, coauthor_stats, coauthor_summary
from elm.stages.label.results import COAUTHOR_COLUMNS
from elm.stages.label.rules import load_rules

RULES = load_rules()


def orders(wins: int):
    """Four coauthor orders of one paper; the true letter wins ``wins`` of them (letter mass 1)."""
    rows = []
    for k in range(4):
        true = "ABCD"[k]
        probs = {c: 0.1 for c in "ABCD"}
        probs[true if k < wins else "ABCD"[(k + 1) % 4]] = 0.7
        rows.append({"paper_id": "p", "kind": "coauthor", "order_index": k, "correct_label": true, "probs": probs})
    return rows


def test_summary_of_a_paper_with_and_without_an_item():
    s = coauthor_summary(orders(3), RULES["letter_mass_min"])
    assert s["mc_coauthor_a"] == 3 and s["mc_coauthor_complete"] and s["mc_coauthor_n_orders"] == 4
    empty = coauthor_summary([], RULES["letter_mass_min"])
    assert math.isnan(empty["mc_coauthor_a"]) and not empty["mc_coauthor_complete"]


def test_the_mark_belongs_to_target_papers_only():
    rows = [{"group": "target", **coauthor_summary(orders(3), 0.5)},      # passes: knows the full list
            {"group": "target", **coauthor_summary(orders(1), 0.5)},      # fails
            {"group": "control", **coauthor_summary(orders(4), 0.5)},     # not a target: no mark
            {"group": "target", **coauthor_summary([], 0.5)}]             # no item: no mark
    df = coauthor_labels(pd.DataFrame(rows), RULES)
    assert list(df["mc_coauthor_outcome"][:3]) == ["pass", "fail", "strong"] and pd.isna(df["mc_coauthor_outcome"][3])
    assert df["knows_full_list"][0] is True and df["knows_full_list"][1] is False
    assert pd.isna(df["knows_full_list"][2]) and pd.isna(df["knows_full_list"][3])
    s = coauthor_stats(df)
    assert (s["n_coauthor_items"], s["n_targets_judged"], s["n_knows_full_list"], s["knows_full_list_share"]) == (3, 2, 1, 0.5)


def test_a_table_without_coauthor_orders_gets_empty_columns():
    df = coauthor_labels(pd.DataFrame([{"group": "target"}]), RULES)
    assert all(pd.isna(df[c][0]) for c in COAUTHOR_COLUMNS)
    assert coauthor_stats(df)["n_coauthor_items"] == 0
