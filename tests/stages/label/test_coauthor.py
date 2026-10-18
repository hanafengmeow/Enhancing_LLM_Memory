"""The coauthor kind as a refinement of the label (elm.stages.label.coauthor): the plain outcome on the
coauthor orders and the knows_full_list mark of the known papers; papers without an item stay empty."""

import math

import pandas as pd

from elm.stages.label.coauthor import coauthor_floor, coauthor_labels, coauthor_stats, coauthor_summary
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
        rows.append({"paper_id": "p", "kind": "coauthor", "order_index": k, "correct_label": true, "probs": probs,
                     "mass": sum(probs.values())})
    return rows


def test_summary_of_a_paper_with_and_without_an_item():
    s = coauthor_summary(orders(3), RULES["letter_mass_min"])
    assert s["mc_coauthor_a"] == 3 and s["mc_coauthor_complete"] and s["mc_coauthor_n_orders"] == 4
    empty = coauthor_summary([], RULES["letter_mass_min"])
    assert math.isnan(empty["mc_coauthor_a"]) and not empty["mc_coauthor_complete"]


def test_the_mark_belongs_to_known_papers_only():
    rows = [{"group": "known", **coauthor_summary(orders(3), 0.5)},      # passes: knows the full list
            {"group": "known", **coauthor_summary(orders(1), 0.5)},      # fails
            {"group": "unknown", **coauthor_summary(orders(4), 0.5)},     # not known: no mark
            {"group": "known", **coauthor_summary([], 0.5)}]             # no item: no mark
    df = coauthor_labels(pd.DataFrame(rows), RULES)
    assert list(df["mc_coauthor_outcome"][:3]) == ["pass", "fail", "strong"] and pd.isna(df["mc_coauthor_outcome"][3])
    assert df["knows_full_list"][0] is True and df["knows_full_list"][1] is False
    assert pd.isna(df["knows_full_list"][2]) and pd.isna(df["knows_full_list"][3])
    s = coauthor_stats(df)
    assert (s["n_coauthor_items"], s["n_known_judged"], s["n_knows_full_list"], s["knows_full_list_share"]) == (3, 2, 1, 0.5)


def test_a_table_without_coauthor_orders_gets_empty_columns():
    df = coauthor_labels(pd.DataFrame([{"group": "known"}]), RULES)
    assert all(pd.isna(df[c][0]) for c in COAUTHOR_COLUMNS)
    assert coauthor_stats(df)["n_coauthor_items"] == 0


def test_both_rules_like_the_team_kind_and_the_floor_check():
    rows = [{"group": "known", "group_tight": "known", "citation_bin": "0-2", **coauthor_summary(orders(4), 0.5)},
            {"group": "known", "group_tight": "unknown", "citation_bin": "0-2", **coauthor_summary(orders(3), 0.5)},
            {"group": "known", "group_tight": "known", "citation_bin": "0-2", **coauthor_summary(orders(1), 0.5)},
            {"group": "recalled", "group_tight": "recalled", "citation_bin": "5-8", **coauthor_summary(orders(4), 0.5)}]
    df = coauthor_labels(pd.DataFrame(rows), RULES)
    # a = 4 with the true letter at 0.7 passes the tightened rule too; a = 3 is uncertain there (it needs a = 4)
    assert list(df["mc_coauthor_outcome_tight"]) == ["strong", "uncertain", "fail", "strong"]
    assert df["knows_full_list_tight"][0] is True and pd.isna(df["knows_full_list_tight"][1])   # not known under the tightened rule
    assert df["knows_full_list_tight"][2] is False and pd.isna(df["knows_full_list_tight"][3])
    s = coauthor_stats(df)
    assert s["n_knows_full_list"] == 2 and s["n_knows_full_list_tight"] == 1
    assert s["coauthor_pass_rate"] == 0.75 and s["coauthor_pass_rate_tight"] == 0.5
    floor = coauthor_floor(df, RULES)
    assert floor["bin"] == RULES["floor_bin"] == "0-2" and floor["n"] == 3
    assert floor["pass_rate"] == 2 / 3 and floor["pass_rate_tight"] == 1 / 3 and floor["exceeded"] is True
