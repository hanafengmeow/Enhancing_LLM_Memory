"""One paper's people and the options of the names question (people/options.py), on the worked example of
conftest.LISTED: the name shown, the candidates counted, who is shown in which order, and what the checks refuse."""

import pytest

from starts_choice.people.options import (ALL, BY_CANDIDATES, check_rows, lists_run_people, paper_people, paper_rows,
                                           show_problem, shown_people)


def test_the_people_of_a_paper_in_the_order_first_written(worked_options):
    """p1's lists: 1 "Ann Lee, Bo Park" (candidates 0, 1), 2 "Quin Wrong" (candidate 2), 3 "Ann Lee" (candidate 3).
    Ann Lee is named by the candidates 0, 1 and 3 and is in the lists 1 and 3."""
    assert paper_people(worked_options["p1"]) == [
        {"person": 0, "name": "Ann Lee", "candidates": 3, "lists": [1, 3], "rank": 1},
        {"person": 1, "name": "Bo Park", "candidates": 2, "lists": [1], "rank": 2},
        {"person": 2, "name": "Quin Wrong", "candidates": 1, "lists": [2], "rank": 3}]
    assert paper_people([]) == []                                  # no option in the lists run: no person


def test_a_person_is_shown_as_the_first_spelling_written(worked_options):
    """p2: one person is written "Len Bass" (option 1), "L. Bass" (option 2), "Leonard Bass" and "L. Bass" (option 3:
    the same person twice in one list; the matcher takes each for "Len Bass"). The person is shown as "Len Bass",
    once, and option 3 is one list of theirs."""
    people = paper_people(worked_options["p2"])
    assert [(p["person"], p["name"]) for p in people] == [(0, "Len Bass"), (1, "Paul Clements"), (2, "Rick Kazman")]
    assert people[0]["lists"] == [1, 2, 3] and people[1]["lists"] == [1, 3] and people[2]["lists"] == [2]


def test_candidates_counts_each_candidate_once_across_the_lists(worked_options):
    """p2: option 1 was written by the candidates 0 and 2, option 2 by candidate 1, option 3 by candidate 3. Len Bass is
    in all three: 4 candidates (not 5 for the two spellings in option 3); Paul Clements in 1 and 3: 3; Rick Kazman: 1.
    A candidate listed under two options (never in a real lists run) would still count once."""
    assert [p["candidates"] for p in paper_people(worked_options["p2"])] == [4, 3, 1]
    twice = [{"option": 1, "names": ["Ann Lee"], "people": [0], "members": [0, 1]},
             {"option": 2, "names": ["Ann Lee", "Bo Park"], "people": [0, 1], "members": [1, 2]}]
    assert [p["candidates"] for p in paper_people(twice)] == [3, 2]


def test_the_options_are_read_in_the_order_of_their_numbers():
    """The first spelling is the one of the lowest option number, whatever the order of the rows given."""
    rows = [{"option": 2, "names": ["L. Bass"], "people": [0], "members": [1]},
            {"option": 1, "names": ["Len Bass"], "people": [0], "members": [0]}]
    assert paper_people(rows) == [{"person": 0, "name": "Len Bass", "candidates": 2, "lists": [1, 2], "rank": 1}]


def test_the_lists_run_s_people_are_not_read_name_by_name():
    """A lists run writes an option's people sorted by number, not in the names' order (found on the real runs,
    2026-12-08): "R. Grebe, H. Witte, M. Scherg" has the people [3, 5, 6], and M. Scherg is person 3 from option 1.
    Read name by name, M. Scherg would be two people and R. Grebe would be M. Scherg. The people are told apart from
    the names: M. Scherg is one person of both lists."""
    rows = [{"option": 1, "names": ["J. Jung", "H. Koenig", "M. Edlinger", "M. Scherg"], "people": [0, 1, 2, 3], "members": [0]},
            {"option": 2, "names": ["R. Grebe", "H. Witte", "M. Scherg"], "people": [3, 5, 6], "members": [1]}]
    people = paper_people(rows)
    assert [(p["person"], p["name"], p["candidates"], p["lists"]) for p in people] == [
        (0, "J. Jung", 1, [1]), (1, "H. Koenig", 1, [1]), (2, "M. Edlinger", 1, [1]), (3, "M. Scherg", 2, [1, 2]),
        (4, "R. Grebe", 1, [2]), (5, "H. Witte", 1, [2])]
    assert lists_run_people(rows) == 6 == len(people) and lists_run_people([]) == 0    # the same number of people here


def test_the_prior_work_s_matcher_decides_who_is_one_person():
    """The core's rule A: a name joins the first person whose first spelling the matcher takes for the same person
    (the same surname and first initial is enough). "J. H. Kim" and "J. S. Kim" are one option, shown as the first
    written; "Peter Wurman" and "Adam Wurman" (the surname only) stay two."""
    rows = [{"option": 1, "names": ["J. H. Kim", "Peter Wurman"], "members": [0]},
            {"option": 2, "names": ["Adam Wurman", "J. S. Kim"], "members": [1]}]
    assert [(p["name"], p["candidates"], p["lists"]) for p in paper_people(rows)] == [
        ("J. H. Kim", 2, [1, 2]), ("Peter Wurman", 1, [1]), ("Adam Wurman", 1, [2])]


def test_show_all_shows_every_person_in_the_order_first_written(worked_options):
    """p3: A One (1 candidate), B Two (2), C Three (3), D Four (1; option 3 writes it before C Three, the lists run's
    people there are [2, 3]). With show all the options keep the order first written, whatever the ranks; every
    person has its option number."""
    options, people = paper_rows(paper_people(worked_options["p3"]), ALL, None)
    assert [(o["option"], o["text"], o["names"], o["person"], o["candidates"], o["lists"]) for o in options] == [
        (1, "A One", ["A One"], 0, 1, [1]), (2, "B Two", ["B Two"], 1, 2, [2]),
        (3, "C Three", ["C Three"], 2, 3, [2, 3]), (4, "D Four", ["D Four"], 3, 1, [3])]
    assert [(p["name"], p["rank"], p["option"]) for p in people] == [("A One", 3, 1), ("B Two", 2, 2), ("C Three", 1, 3), ("D Four", 4, 4)]
    check_rows("p3", options, people)


def test_show_k_shows_the_k_people_with_the_most_candidates_a_tie_by_first_written(worked_options):
    """p3 with show 3: C Three (3 candidates), B Two (2), then A One, which ties with D Four at 1 candidate and was
    written first. The options are in the order of the ranks; D Four stays in the people rows with no option."""
    options, people = paper_rows(paper_people(worked_options["p3"]), 3, BY_CANDIDATES)
    assert [(o["option"], o["text"], o["candidates"]) for o in options] == [(1, "C Three", 3), (2, "B Two", 2), (3, "A One", 1)]
    assert [(p["name"], p["rank"], p["option"]) for p in people] == [("A One", 3, 3), ("B Two", 2, 2), ("C Three", 1, 1), ("D Four", 4, None)]
    check_rows("p3", options, people)
    assert [o["text"] for o in paper_rows(paper_people(worked_options["p3"]), 1, BY_CANDIDATES)[0]] == ["C Three"]


def test_a_paper_with_fewer_than_k_people_shows_them_all(worked_options):
    """p5 has two people, both named by all four candidates: show 3 shows both, the one written first at number 1."""
    options, people = paper_rows(paper_people(worked_options["p5"]), 3, BY_CANDIDATES)
    assert [(o["option"], o["text"]) for o in options] == [(1, "Ivy Chen"), (2, "Jo Kim")]
    assert [p["option"] for p in people] == [1, 2]
    assert paper_rows([], 3, BY_CANDIDATES) == ([], []) and paper_rows([], ALL, None) == ([], [])
    check_rows("p4", [], [])


@pytest.mark.parametrize("show, rank_by, message", [
    ("all", "candidates", "show 'all' takes rank_by null"), (3, None, "show 3 needs rank_by 'candidates'"),
    (3, "lists", "show 3 needs rank_by 'candidates'"), ("all", "lists", "show 'all' takes rank_by null"),
    (0, "candidates", "at least 1"), (-2, "candidates", "at least 1"), (True, "candidates", "at least 1"),
    ("3", "candidates", "at least 1"), (None, None, "at least 1"), (2.0, "candidates", "at least 1"),
    ("ALL", None, "at least 1")])
def test_a_show_and_rank_by_that_do_not_fit_are_refused(show, rank_by, message):
    assert message in show_problem(show, rank_by)
    with pytest.raises(ValueError, match=message):
        shown_people([], show, rank_by)


def test_the_two_pairs_that_fit():
    assert show_problem("all", None) is None and show_problem(1, "candidates") is None and show_problem(40, "candidates") is None


def test_the_lists_run_s_people_are_never_read_for_the_people():
    """Rows without ``people``, or with numbers that say otherwise, give the same people: only the names decide."""
    rows = [{"option": 1, "names": ["Ann Lee"], "members": [0, 1]}, {"option": 2, "names": ["A. Lee", "Bo Park"], "members": [2]}]
    want = [{"person": 0, "name": "Ann Lee", "candidates": 3, "lists": [1, 2], "rank": 1},
            {"person": 1, "name": "Bo Park", "candidates": 1, "lists": [2], "rank": 2}]
    assert paper_people(rows) == want
    assert paper_people([{**rows[0], "people": [7]}, {**rows[1], "people": [8, 9]}]) == want


def _rows(worked_options):
    return paper_rows(paper_people(worked_options["p1"]), ALL, None)


@pytest.mark.parametrize("change, message", [
    (lambda o, p: o[1].update(option=3), "its options are numbered \\[1, 3, 3\\], not 1 to 3"),
    (lambda o, p: o[0].update(text="", names=[""]), "option 1: its name is empty"),
    (lambda o, p: o[0].update(text="Ann  Lee", names=["Ann  Lee"]), "option 1: its name 'Ann  Lee' is not on one line"),
    (lambda o, p: o[0].update(text="Ann\nLee", names=["Ann\nLee"]), "is not on one line"),
    (lambda o, p: o[0].update(text=" Ann Lee", names=[" Ann Lee"]), "is not on one line"),
    (lambda o, p: o[0].update(text="Ann Lee.", names=["Ann Lee."]), "without a final full stop"),
    (lambda o, p: o[0].update(names=["Ann Lee", "Bo Park"]), "option 1: its names \\['Ann Lee', 'Bo Park'\\] are not its one name"),
    (lambda o, p: o[2].update(text="Ann Lee", names=["Ann Lee"]), "two options show the same text 'Ann Lee'"),
    (lambda o, p: o[2].update(person=0), "two options are the same person 0"),
    (lambda o, p: p[2].update(person=1), "two people rows are the same person 1"),
    (lambda o, p: p[2].update(rank=2), "its people have the ranks \\[1, 2, 2\\], not 1 to 3"),
    (lambda o, p: p[0].update(option=None), "the option numbers of its people are not the numbers of its options"),
    (lambda o, p: p[0].update(option=2), "the option numbers of its people"),
    (lambda o, p: o.pop(), "the option numbers of its people")])
def test_rows_that_must_not_be_written_are_refused(worked_options, change, message):
    options, people = _rows(worked_options)
    check_rows("p1", options, people)                                    # as built: fine
    change(options, people)
    with pytest.raises(ValueError, match="paper p1: .*" + message):
        check_rows("p1", options, people)


def test_a_name_of_dots_only_is_shown_as_the_lists_run_wrote_it():
    """numbered.one_line keeps a "name" of dots only as written, so the check lets it pass as the lists run's does."""
    options, people = paper_rows(paper_people([{"option": 1, "names": ["..."], "people": [0], "members": [0]}]), ALL, None)
    check_rows("p", options, people)
