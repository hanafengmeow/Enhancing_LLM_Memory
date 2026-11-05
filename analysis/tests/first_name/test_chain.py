"""chain.py: the later names of a greedy answer are counted from m and first_is_any_true, answers with one name are left
out, a row where m exceeds the later names is capped and counted, the shares and their difference come out as the worked
example says, and the bootstrap interval holds the point difference."""

from analysis.first_name import chain
from analysis.first_name.results import ALL_BINS

# paper: (names, m, first_is_any_true, group, bin)
GREEDY = {
    "a": (4, 3, 1, "known", "0-2"),      # first true, 2 of 3 later names true
    "b": (3, 1, 1, "known", "0-2"),      # first true, no later true name
    "c": (5, 1, 0, "known", "3-4"),      # first wrong, 1 of 4 later names true
    "d": (2, 0, 0, "known", "3-4"),      # first wrong, none
    "e": (1, 1, 1, "known", "3-4"),      # one name: left out
    "f": (2, 2, 0, "unknown", "0-2"),    # inconsistent: m 2 > 1 later name, capped to 1
}


def _rows():
    greedy = {pid: {"paper_id": pid, "n_names": n, "m": m, "first_is_any_true": f} for pid, (n, m, f, _, _) in GREEDY.items()}
    labels = {pid: {"paper_id": pid, "group": g, "citation_bin": b} for pid, (_, _, _, g, b) in GREEDY.items()}
    return greedy, labels


def test_later_names_of_one_answer():
    assert chain.later_names({"n_names": 4, "m": 3, "first_is_any_true": 1}) == {"first_true": 1, "rest_n": 3, "rest_true": 2, "inconsistent": False}
    assert chain.later_names({"n_names": 1, "m": 1, "first_is_any_true": 1}) is None
    assert chain.later_names({"n_names": 2, "m": 2, "first_is_any_true": 0}) == {"first_true": 0, "rest_n": 1, "rest_true": 1, "inconsistent": True}


def test_the_group_rows_follow_the_worked_example():
    per_group, per_bin = chain.chain_tables(*_rows(), n_boot=200, seed=0)
    known = next(r for r in per_group if r["group"] == "known")
    assert known["citation_bin"] == ALL_BINS
    assert (known["papers_first_true"], known["papers_first_wrong"]) == (2, 2)
    assert known["rest_any_first_true"] == 0.5 and known["rest_any_first_wrong"] == 0.5     # a yes, b no; c yes, d no
    assert known["rest_names_share_first_true"] == 2 / 5 and known["rest_names_share_first_wrong"] == 1 / 5
    assert known["diff_rest_any"] == 0.0 and known["diff_ci_low"] <= 0.0 <= known["diff_ci_high"]
    assert known["n_inconsistent"] == 0
    unknown = next(r for r in per_group if r["group"] == "unknown")
    assert unknown["n_inconsistent"] == 1 and unknown["rest_names_share_first_wrong"] == 1.0
    assert [(r["group"], r["citation_bin"]) for r in per_bin] == [("known", "0-2"), ("known", "3-4"), ("unknown", "0-2")]


def test_a_side_without_papers_gives_nan_shares_and_interval():
    greedy, labels = _rows()
    greedy = {k: v for k, v in greedy.items() if k in ("c", "d")}
    labels = {k: v for k, v in labels.items() if k in ("c", "d")}
    row = chain.chain_tables(greedy, labels, n_boot=10, seed=0)[0][0]
    assert row["papers_first_true"] == 0 and row["rest_any_first_true"] != row["rest_any_first_true"]   # NaN
    assert row["diff_ci_low"] != row["diff_ci_low"]
