"""The threshold fit of design section 7.1 on hand-made papers: each paper's curve (the true and made-up names, M and
H, of the selection at every threshold) comes from a table written here, so the objective, its constraint and its tie
rules are checked without any name matching.

Worked example (papers a and b; greedy H: a 1, b 0, so the budget is H <= 1):
    a: scores 1: 0.9, 2: 0.5, 3: 0.2; selections {1} M 1 H 0, {1, 2} M 1 H 1, {1, 2, 3} M 2 H 2
    b: scores 1: 0.7, 2: 0.3;          selections {1} M 0 H 1, {1, 2} M 1 H 1
    tau 0.9: M 1 H 0; tau 0.7: M 1 H 1; tau 0.5: M 1 H 2 (over); 0.3: M 2 H 2 (over); 0.2: M 3 H 3 (over)
    -> tau 0.9 (the largest M within the budget, then the smaller H)
"""

import pytest

from starts_choice.select.calibration import block_folds, calibrate, fit_tau, outcome_at, paper_curve

A = ({1: 0.9, 2: 0.5, 3: 0.2}, {(): (0, 0), (1,): (1, 0), (1, 2): (1, 1), (1, 2, 3): (2, 2)})
B = ({1: 0.7, 2: 0.3}, {(): (0, 0), (1,): (0, 1), (1, 2): (1, 1)})
D = ({1: 1.0}, {(): (0, 0), (1,): (0, 1)})                              # its one name is made up
E = ({1: 0.9, 2: 0.4}, {(): (0, 0), (1,): (0, 1), (1, 2): (1, 2)})


def curve(paper, votes=None, calls=None):
    """The curve of a hand-made paper: ``paper`` = (scores, {sorted selection: (M, H)})."""
    scores, table = paper

    def outcome(selected):
        key = tuple(sorted(selected))
        if calls is not None:
            calls.append(key)
        return table[key]
    return paper_curve(scores, votes, outcome)


def test_the_worked_example():
    got = fit_tau({"a": curve(A), "b": curve(B)}, {"a": 1, "b": 0})
    assert (got["tau"], got["m"], got["h"], got["budget"]) == (0.9, 1, 0, 1)


def test_every_threshold_selects_every_score_at_or_above_it_ties_whole():
    scores, table = {1: 0.5, 2: 0.5, 3: 0.1}, {(): (0, 0), (1, 2): (1, 1), (1, 2, 3): (1, 2)}
    c = paper_curve(scores, None, lambda s: table[tuple(sorted(s))])
    assert outcome_at(c, 0.5)["selected"] == [1, 2]                     # the tie at tau is taken whole
    assert outcome_at(c, 0.3)["selected"] == [1, 2] and outcome_at(c, 0.1)["selected"] == [1, 2, 3]
    assert outcome_at(c, 0.6)["selected"] == [] and outcome_at(c, None)["selected"] == []      # None: select nobody
    assert (outcome_at(c, 0.1)["m"], outcome_at(c, 0.1)["h"]) == (1, 2)


def test_each_distinct_selection_is_scored_once():
    calls = []
    c = curve(A, calls=calls)
    assert len(calls) == len(set(calls)) and set(calls) == {(), (1,), (1, 2), (1, 2, 3)}
    assert [outcome_at(c, t)["selected"] for t in (1.0, 0.9, 0.6, 0.5, 0.2, -5.0)] == [[], [1], [1], [1, 2], [1, 2, 3], [1, 2, 3]]


def test_the_largest_m_within_the_budget_wins_over_a_smaller_h():
    got = fit_tau({"e": curve(E)}, {"e": 2})                            # 0.9: M 0 H 1; 0.4: M 1 H 2 (= budget)
    assert (got["tau"], got["m"], got["h"]) == (0.4, 1, 2)


def test_equal_m_and_h_go_to_the_higher_tau():
    tie = ({1: 0.8, 2: 0.6}, {(): (0, 0), (1,): (1, 0), (1, 2): (1, 0)})
    assert fit_tau({"c": curve(tie)}, {"c": 0})["tau"] == 0.8


def test_selecting_nobody_is_allowed_and_wins_when_every_selection_breaks_the_budget():
    got = fit_tau({"d": curve(D)}, {"d": 0})                            # greedy H 0: one made-up name is too many
    assert (got["tau"], got["m"], got["h"], got["budget"]) == (None, 0, 0, 0)
    nothing = fit_tau({"d": curve(D), "e": curve(E)}, {"d": 0, "e": 0})
    assert nothing["tau"] is None


def test_the_candidate_taus_are_the_training_scores_and_nobody():
    """A threshold between two observed scores is never returned: only an observed score or None."""
    got = fit_tau({"a": curve(A), "b": curve(B), "e": curve(E)}, {"a": 2, "b": 2, "e": 2})
    observed = {s for p in (A, B, E) for s in p[0].values()}
    assert got["tau"] in observed | {None}
    assert got["n_taus"] == len(observed) + 1                           # the distinct scores + select nobody


def test_the_comparative_method_needs_a_vote_even_at_tau_zero():
    """B's scores are votes / appearances: an option with no vote scores 0 and is never selected, even at tau 0, so tau
    0 selects what the smallest positive score selects and the higher tau wins the tie."""
    scores, votes, table = {1: 0.0, 2: 0.25, 3: 0.0}, {1: 0, 2: 2, 3: 0}, {(): (0, 0), (2,): (1, 0)}
    c = paper_curve(scores, votes, lambda s: table[tuple(sorted(s))])
    assert outcome_at(c, 0.0)["selected"] == [2] and outcome_at(c, -1.0)["selected"] == [2]
    assert fit_tau({"p": c}, {"p": 0})["tau"] == 0.25
    only_zero = paper_curve({1: 0.0}, {1: 0}, lambda s: {(): (0, 0)}[tuple(s)])
    assert outcome_at(only_zero, 0.0)["selected"] == []


def test_an_empty_pool_selects_nobody_at_every_tau():
    c = paper_curve({}, None, lambda s: {(): (0, 0)}[tuple(s)])
    assert [outcome_at(c, t)["selected"] for t in (None, 0.0, -9.0)] == [[], [], []]
    assert fit_tau({"z": c, "a": curve(A)}, {"z": 0, "a": 1})["tau"] == 0.9


def test_folds_keep_a_block_whole_and_are_seeded():
    blocks = {"p1": 1, "p2": 1, "p3": 1, "p4": 2, "p5": 3, "p6": 3, "p7": 4, "p8": 5, "p9": 6}
    folds = block_folds(blocks, 3, seed=0)
    assert set(folds) == set(blocks) and set(folds.values()) == {0, 1, 2}
    for b in set(blocks.values()):
        assert len({folds[p] for p in blocks if blocks[p] == b}) == 1, b       # a block is never split
    assert block_folds(blocks, 3, seed=0) == folds
    assert block_folds(dict(reversed(list(blocks.items()))), 3, seed=0) == folds   # not the order the papers come in
    with pytest.raises(ValueError, match="block"):
        block_folds({"p1": 1, "p2": 1, "p3": 2}, 3, seed=0)                  # 2 blocks cannot fill 3 folds
    with pytest.raises(ValueError, match="fold"):
        block_folds(blocks, 1, seed=0)


def test_out_of_fold_taus_and_the_refit():
    """Fold 0 = {a, b}, fold 1 = {e, d}. Held out fold 0, the fit on e and d finds no true name within the budget and
    selects nobody; held out fold 1, the fit on a and b gives the worked example's 0.9. Every tune paper gets its own
    fold's tau; the frozen tau is the fit on all four."""
    curves = {"a": curve(A), "b": curve(B), "e": curve(E), "d": curve(D)}
    greedy_h = {"a": 1, "b": 0, "e": 2, "d": 0}
    folds = {"a": 0, "b": 0, "e": 1, "d": 1}
    got = calibrate(curves, greedy_h, folds)
    by_fold = {f["fold"]: f for f in got["folds"]}
    assert (by_fold[0]["tau"], by_fold[1]["tau"]) == (None, 0.9)
    for f in (0, 1):
        train = {p: c for p, c in curves.items() if folds[p] != f}
        assert by_fold[f]["tau"] == fit_tau(train, {p: greedy_h[p] for p in train})["tau"]
        assert by_fold[f]["papers"] == sum(folds[p] == f for p in curves)
    assert got["oof"] == {p: {"fold": folds[p], "tau": by_fold[folds[p]]["tau"]} for p in curves}
    assert got["tau"] == fit_tau(curves, greedy_h)["tau"] and got["fit"] == fit_tau(curves, greedy_h)


def test_a_paper_without_a_fold_or_a_greedy_h_is_refused():
    curves = {"a": curve(A), "b": curve(B)}
    with pytest.raises(ValueError, match="b"):
        calibrate(curves, {"a": 1, "b": 0}, {"a": 0})
    with pytest.raises(ValueError, match="b"):
        fit_tau(curves, {"a": 1})
