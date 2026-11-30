"""numbered.py, the design's worked examples: the seeded base order (the same seed and paper give the same order,
another paper or seed another one, always a complete permutation, independent of the input order), the rotations of
that order (n = 30, 4, 2, 1; every option once in each third), and the options numbered from 1."""

from shared_core.authorship.questions.numbered import numbered_options, rotated, shifts, shuffled

OPTIONS = [{"id": i, "text": f"t{i}"} for i in range(10)]


def test_the_seeded_base_order_is_fixed_per_seed_and_paper_and_a_complete_permutation():
    a = [o["id"] for o in shuffled(OPTIONS, 42, "paper-a")]
    assert a == [o["id"] for o in shuffled(OPTIONS, 42, "paper-a")]                 # same seed, same paper: same order
    assert a == [o["id"] for o in shuffled(list(reversed(OPTIONS)), 42, "paper-a")]  # not the order it was given in
    assert a != [o["id"] for o in shuffled(OPTIONS, 42, "paper-b")]                 # another paper: another order
    assert a != [o["id"] for o in shuffled(OPTIONS, 43, "paper-a")]                 # another seed: another order
    assert a != list(range(10))                                                     # not the order first written
    assert sorted(a) == list(range(10))                                             # every option once
    assert shuffled(OPTIONS, 42, "paper-a")[0] is OPTIONS[a[0]]                     # the options themselves, not copies


def test_the_rotations_of_the_design():
    assert shifts(30, 3) == [0, 10, 20]
    assert shifts(4, 3) == [0, 1, 2]
    assert shifts(2, 3) == [0, 1]                                  # shifts 0, 0, 1: the distinct ones
    assert shifts(1, 3) == [0]
    assert shifts(30, 5) == [0, 6, 12, 18, 24]                     # n_orders is a setting, not a constant


def test_every_option_stands_once_in_each_third_of_thirty_and_keeps_its_neighbours():
    base = list(range(30))
    positions = {opt: [rotated(base, s).index(opt) for s in shifts(30, 3)] for opt in base}
    assert positions[0] == [0, 20, 10] and positions[29] == [29, 19, 9]
    assert all(sorted(p[i] // 10 for i in range(3)) == [0, 1, 2] for p in positions.values())
    for s in shifts(30, 3):                                        # within a third the base order is kept
        order = rotated(base, s)
        assert all(order[i + 1] == (order[i] + 1) % 30 for i in range(29))
    assert rotated(["x", "y", "z"], 1) == ["y", "z", "x"]


def test_the_rotations_turn_the_shuffled_order_not_the_order_first_written():
    base = shuffled(OPTIONS, 42, "paper-a")
    for s in shifts(10, 3):
        shown = [o["id"] for o in rotated(base, s)]
        assert shown == [base[(i + s) % 10]["id"] for i in range(10)]
    assert [o["id"] for o in rotated(base, 0)] != [o["id"] for o in OPTIONS]


def test_options_are_numbered_from_one_one_per_line():
    assert numbered_options(["A. One", "B. Two; C. Three"]) == "1: A. One\n2: B. Two; C. Three"
