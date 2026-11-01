"""numbered.py, the design's worked examples: the rotations (n = 30, 4, 2, 1; every option early, middle and late),
the options numbered from 1, the integers of an answer split by range, and the votes and majority of a paper's
orders (unparsed orders count among the orders asked; a missing or doubled order is refused)."""

import pytest

from gen_select.choose.numbered import numbered_options, rotated, shifts, split_numbers, tally


def test_the_rotations_of_the_design():
    assert shifts(30, 3) == [0, 10, 20]
    assert shifts(4, 3) == [0, 1, 2]
    assert shifts(2, 3) == [0, 1]                                  # shifts 0, 0, 1: the distinct ones
    assert shifts(1, 3) == [0]
    assert shifts(30, 5) == [0, 6, 12, 18, 24]                     # n_orders is a setting, not a constant
    with pytest.raises(ValueError):
        shifts(0, 3)


def test_every_option_stands_early_middle_and_late_in_three_orders_of_thirty():
    base = list(range(30))
    positions = {opt: [rotated(base, s).index(opt) for s in shifts(30, 3)] for opt in base}
    assert positions[0] == [0, 20, 10] and positions[29] == [29, 19, 9]
    assert all(sorted(p[i] // 10 for i in range(3)) == [0, 1, 2] for p in positions.values())
    assert rotated(["x", "y", "z"], 1) == ["y", "z", "x"]


def test_options_are_numbered_from_one_one_per_line():
    assert numbered_options(["A. One", "B. Two; C. Three"]) == "1: A. One\n2: B. Two; C. Three"


def test_integers_split_by_range_deduplicated_in_order():
    assert split_numbers("3, 7, 3, 0", 5) == ([3], [7, 0])
    assert split_numbers("12", 30) == ([12], []) and split_numbers("31", 30) == ([], [31])
    assert split_numbers("", 5) == ([], []) and split_numbers(None, 5) == ([], [])


def _rows(chosen):
    return [{"order": k, "chosen": c} for k, c in enumerate(chosen)]


def test_votes_and_the_majority_of_the_orders_asked():
    assert tally([5, 9, 2], _rows([[5], [9], [2]]), 3) == ([1, 1, 1], [])           # all different: no majority
    assert tally([5, 9, 2], _rows([[5], [5], [9]]), 3) == ([2, 1, 0], [5])          # 2 of 3
    assert tally([5, 9, 2], _rows([[5], None, None]), 3) == ([1, 0, 0], [])         # unparsed orders count as asked
    assert tally([1, 2, 4], _rows([[1, 4], [4], [2, 4]]), 3) == ([1, 1, 3], [4])    # names: every option over half
    assert tally([1, 2], _rows([[1], [2]]), 2) == ([1, 1], [])                      # 1 of 2 is not more than half
    with pytest.raises(ValueError):
        tally([5, 9, 2], _rows([[5], [5]]), 3)                                      # an order missing
    with pytest.raises(ValueError):
        tally([5, 9, 2], [{"order": 0, "chosen": [5]}] * 3, 3)                      # an order doubled
