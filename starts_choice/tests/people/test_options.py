"""One paper's spellings and the options of the names question (people/options.py), on the worked example of
conftest.LISTED and the Kato paper (conftest.KATO): every spelling a candidate in an option wrote is shown, nothing
merged (the user, 2026-12-09), each spelling's person recorded, the candidates counted, who is shown in which order,
the agreement of a lists run's candidates and options, and what the checks refuse."""

import re

import pytest

from starts_choice.lists.results import FLAG_MEANING
from starts_choice.people.options import (ALL, BY_CANDIDATES, check_rows, flagged_spelling, lists_run_people,
                                           members_problem, paper_rows, paper_spellings, show_problem, shown_spellings)


EXCLUDE = tuple(FLAG_MEANING)          # what the design's lists runs exclude: every flag


def spell(rows: list[dict], written: dict | None = None) -> list[dict]:
    """paper_spellings of hand-written option rows (``option``, ``names``, ``members``; ``shown`` the first member
    unless given), each member writing its option's names unless ``written`` ({candidate: names}) says otherwise."""
    rows = [{"shown": r["members"][0], **r} for r in rows]
    names = {m: r["names"] for r in rows for m in r["members"]} | (written or {})
    return paper_spellings(rows, [{"candidate": c, "names": n} for c, n in sorted(names.items())], EXCLUDE)


def test_the_spellings_of_a_paper_in_the_order_first_written(worked_options, worked_candidates):
    """p1's lists: 1 "Ann Lee, Bo Park" (candidates 0, 1), 2 "Quin Wrong" (candidate 2), 3 "Ann Lee" (candidate 3).
    "Ann Lee" is one spelling, written by the candidates 0, 1 and 3, in the lists 1 and 3."""
    assert paper_spellings(worked_options["p1"], worked_candidates["p1"], EXCLUDE) == [
        {"spelling": 0, "name": "Ann Lee", "person": 0, "candidates": 3, "lists": [1, 3], "rank": 1},
        {"spelling": 1, "name": "Bo Park", "person": 1, "candidates": 2, "lists": [1], "rank": 2},
        {"spelling": 2, "name": "Quin Wrong", "person": 2, "candidates": 1, "lists": [2], "rank": 3}]
    assert paper_spellings([], worked_candidates["p4"], EXCLUDE) == []       # no option in the lists run: no spelling


def test_every_member_s_spelling_is_shown_the_kato_paper(kato):
    """The fix of 2026-12-09 (independent check of the people runs; conftest.KATO): option 2 shows candidate 1's
    "Takashi Kato, Shigeo Asano"; its members 18, 22 and 28 wrote "Teruhiko Kato", "Tsuneo Kato" and "Takeo Kato"
    with "Shigeo Asano". All four Katos are spellings and options, after the shown names, by candidate number; each
    Kato was written by one candidate, Shigeo Asano by 4; the matcher takes the four Katos for one person (recorded
    only). Candidate 5's "Tadashi Kato" is in a flagged list, in no option: it stays out."""
    options, written = kato
    rows = [{"option": i, "names": n, "members": m, "shown": m[0]} for i, (n, _, m) in enumerate(options, 1)]
    names = {m: r["names"] for r in rows for m in r["members"]} | written
    candidates = [{"candidate": c, "names": names.get(c, []), "option": next((r["option"] for r in rows if c in r["members"]), None)}
                  for c in range(29)]
    assert members_problem(rows, candidates) is None
    spellings = paper_spellings(rows, candidates, EXCLUDE)
    assert [(s["spelling"], s["name"], s["person"], s["candidates"], s["lists"], s["rank"]) for s in spellings] == [
        (0, "Ken Ito", 0, 1, [1], 2), (1, "Takashi Kato", 1, 1, [2], 3), (2, "Shigeo Asano", 2, 4, [2], 1),
        (3, "Teruhiko Kato", 1, 1, [2], 4), (4, "Tsuneo Kato", 1, 1, [2], 5), (5, "Takeo Kato", 1, 1, [2], 6)]
    options_shown, _ = paper_rows(spellings, ALL, None)
    assert [o["text"] for o in options_shown] == ["Ken Ito", "Takashi Kato", "Shigeo Asano", "Teruhiko Kato",
                                                  "Tsuneo Kato", "Takeo Kato"]


def test_within_an_option_the_shown_member_first_then_the_others_by_number():
    """Option 1 is shown as candidate 4's "Ann Lee, Bo Park"; candidate 2 wrote "A. Lee; Bo Park" and candidate 7
    "Bo Park; Ann  Lee.; Ann Lee" (on one line "Ann Lee", the same spelling; written twice, counted once). The order:
    the shown names first, so the option's names keep their places, then candidate 2's, then candidate 7's (nothing
    new). Ann Lee: candidates 4 and 7; A. Lee: candidate 2; Bo Park: all three."""
    rows = [{"option": 1, "names": ["Ann Lee", "Bo Park"], "members": [2, 4, 7], "shown": 4},
            {"option": 2, "names": ["Quin Wrong"], "members": [0]}]
    got = spell(rows, {2: ["A. Lee", "Bo Park"], 7: ["Bo Park", "Ann  Lee.", "Ann Lee"]})
    assert [(s["name"], s["candidates"], s["lists"]) for s in got] == [
        ("Ann Lee", 2, [1]), ("Bo Park", 3, [1]), ("A. Lee", 1, [1]), ("Quin Wrong", 1, [2])]


def _agreeing():
    rows = [{"option": 1, "names": ["Ann Lee", "Bo Park"], "members": [0, 2], "shown": 0},
            {"option": 2, "names": ["Quin Wrong"], "members": [3], "shown": 3}]
    candidates = [{"candidate": 0, "names": ["Ann Lee", "Bo Park", "Ann Lee."], "option": 1},
                  {"candidate": 1, "names": ["Zed Out"], "option": None},
                  {"candidate": 2, "names": ["A. Lee", "B. Park"], "option": 1},
                  {"candidate": 3, "names": ["Quin  Wrong"], "option": 2}]
    return rows, candidates


@pytest.mark.parametrize("change, message", [
    (lambda o, c: c[2].update(option=None), "disagree for the candidates \\[2\\] \\(members: \\[1\\], candidates.jsonl: \\[None\\]\\)"),
    (lambda o, c: c[1].update(option=2), "disagree for the candidates \\[1\\] \\(members: \\[None\\], candidates.jsonl: \\[2\\]\\)"),
    (lambda o, c: c[3].update(option=1), "disagree for the candidates \\[3\\]"),
    (lambda o, c: o[1].update(members=[3, 9]), "disagree for the candidates \\[9\\]"),
    (lambda o, c: c.pop(), "disagree for the candidates \\[3\\]"),
    (lambda o, c: o[0].update(shown=2), "option 1: its names \\['Ann Lee', 'Bo Park'\\] are not the names of its shown candidate 2"),
    (lambda o, c: o[1].update(shown=1), "option 2: .* not the names of its shown candidate 1"),
    (lambda o, c: c[0].update(names=["Bo Park", "Ann Lee"]), "option 1: .* not the names of its shown candidate 0")])
def test_a_lists_run_whose_candidates_and_options_disagree_is_found(change, message):
    """The candidates' option numbers are the options' members, and the shown candidate's names (on one line, each
    once: "Ann Lee." is "Ann Lee" again) are the option's names; otherwise the lists run does not fit."""
    rows, candidates = _agreeing()
    assert members_problem(rows, candidates) is None and members_problem([], []) is None
    change(rows, candidates)
    problem = members_problem(rows, candidates)
    assert problem and re.search(message, problem)


def test_every_spelling_is_shown_and_one_person_s_spellings_are_not_merged(worked_options, worked_candidates):
    """p2: one person written "Len Bass" (option 1), "L. Bass" (option 2), "Leonard Bass" and "L. Bass" (option 3).
    Each distinct text is its own option, in the order first written; the three share the recorded person 0 (the
    matcher takes each for "Len Bass"); "L. Bass", written in options 2 and 3, is one spelling of two lists."""
    spellings = paper_spellings(worked_options["p2"], worked_candidates["p2"], EXCLUDE)
    assert [(s["spelling"], s["name"], s["person"], s["lists"]) for s in spellings] == [
        (0, "Len Bass", 0, [1]), (1, "Paul Clements", 1, [1, 3]), (2, "L. Bass", 0, [2, 3]), (3, "Rick Kazman", 2, [2]),
        (4, "Leonard Bass", 0, [3])]
    options, _ = paper_rows(spellings, ALL, None)
    assert [o["text"] for o in options] == ["Len Bass", "Paul Clements", "L. Bass", "Rick Kazman", "Leonard Bass"]


def test_two_people_the_matcher_takes_for_one_are_both_shown():
    """The case that ended the merging (the user, 2026-12-09; lists run lists/2026-12-01_qwen3-32b_starts-all-v3):
    "Karen L. Schmitz" and "Kathryn H. Schmitz" share a surname and a first initial, and so do "Tetsuo Imai" and
    "Toshio Imai". The core's rule takes each pair for one person (recorded), but every one of the four is an option."""
    rows = [{"option": 1, "names": ["Karen L. Schmitz", "Tetsuo Imai"], "members": [0]},
            {"option": 2, "names": ["Kathryn H. Schmitz", "Toshio Imai"], "members": [1]}]
    options, spellings = paper_rows(spell(rows), ALL, None)
    assert [(o["option"], o["text"], o["person"]) for o in options] == [
        (1, "Karen L. Schmitz", 0), (2, "Tetsuo Imai", 1), (3, "Kathryn H. Schmitz", 0), (4, "Toshio Imai", 1)]
    check_rows("p", options, spellings)


def test_candidates_counts_each_candidate_once_across_the_lists(worked_options, worked_candidates):
    """p2: option 1 was written by the candidates 0 and 2, option 2 by candidate 1, option 3 by candidate 3. "L. Bass"
    is in options 2 and 3: 2 candidates; "Paul Clements" in 1 and 3: 3. A candidate that wrote a spelling twice
    ("Ann Lee; Ann Lee") counts once: "Ann Lee" below is written by the candidates 0, 1 and 2, not 4."""
    assert [s["candidates"] for s in paper_spellings(worked_options["p2"], worked_candidates["p2"], EXCLUDE)] == [2, 3, 2, 1, 1]
    twice = [{"option": 1, "names": ["Ann Lee"], "members": [0, 1]},
             {"option": 2, "names": ["Ann Lee", "Bo Park"], "members": [2]}]
    assert [s["candidates"] for s in spell(twice, {1: ["Ann Lee", "Ann Lee"]})] == [3, 1]


def test_the_options_are_read_in_the_order_of_their_numbers():
    """The first spelling is the one of the lowest option number, whatever the order of the rows given."""
    rows = [{"option": 2, "names": ["L. Bass"], "members": [1]}, {"option": 1, "names": ["Len Bass"], "members": [0]}]
    assert [s["name"] for s in spell(rows)] == ["Len Bass", "L. Bass"]


def test_the_lists_run_s_people_are_never_read():
    """A lists run writes an option's people sorted by number, not in the names' order (2026-12-08): "R. Grebe, H.
    Witte, M. Scherg" with the people [3, 5, 6]. Rows without ``people``, or with numbers that say otherwise, give
    the same spellings and persons: only the names decide. ``lists_run_people`` reads them for the count only."""
    rows = [{"option": 1, "names": ["J. Jung", "M. Scherg"], "people": [0, 3], "members": [0]},
            {"option": 2, "names": ["R. Grebe", "H. Witte", "M. Scherg"], "people": [3, 5, 6], "members": [1]}]
    want = spell(rows)
    assert [(s["name"], s["person"], s["lists"]) for s in want] == [
        ("J. Jung", 0, [1]), ("M. Scherg", 1, [1, 2]), ("R. Grebe", 2, [2]), ("H. Witte", 3, [2])]
    assert spell([{k: v for k, v in r.items() if k != "people"} for r in rows]) == want
    assert lists_run_people(rows) == 4 and lists_run_people([]) == 0


def test_show_all_shows_every_spelling_in_the_order_first_written(worked_options, worked_candidates):
    """p3: A One (1 candidate), B Two (2), C Three (3), D Four (1; option 3 writes it before C Three). With show all
    the options keep the order first written, whatever the ranks; every spelling has its option number."""
    options, spellings = paper_rows(paper_spellings(worked_options["p3"], worked_candidates["p3"], EXCLUDE), ALL, None)
    assert [(o["option"], o["text"], o["names"], o["spelling"], o["person"], o["candidates"], o["lists"]) for o in options] == [
        (1, "A One", ["A One"], 0, 0, 1, [1]), (2, "B Two", ["B Two"], 1, 1, 2, [2]),
        (3, "C Three", ["C Three"], 2, 2, 3, [2, 3]), (4, "D Four", ["D Four"], 3, 3, 1, [3])]
    assert [(s["name"], s["rank"], s["option"]) for s in spellings] == [
        ("A One", 3, 1), ("B Two", 2, 2), ("C Three", 1, 3), ("D Four", 4, 4)]
    check_rows("p3", options, spellings)


def test_show_k_shows_the_k_spellings_with_the_most_candidates_a_tie_by_first_written(worked_options, worked_candidates):
    """p3 with show 3: C Three (3 candidates), B Two (2), then A One, which ties with D Four at 1 candidate and was
    written first. The options are in the order of the ranks; D Four stays in the spelling rows with no option."""
    options, spellings = paper_rows(paper_spellings(worked_options["p3"], worked_candidates["p3"], EXCLUDE), 3, BY_CANDIDATES)
    assert [(o["option"], o["text"], o["candidates"]) for o in options] == [(1, "C Three", 3), (2, "B Two", 2), (3, "A One", 1)]
    assert [(s["name"], s["rank"], s["option"]) for s in spellings] == [
        ("A One", 3, 3), ("B Two", 2, 2), ("C Three", 1, 1), ("D Four", 4, None)]
    check_rows("p3", options, spellings)
    assert [o["text"] for o in paper_rows(paper_spellings(worked_options["p3"], worked_candidates["p3"], EXCLUDE), 1, BY_CANDIDATES)[0]] == ["C Three"]


def test_a_paper_with_fewer_than_k_spellings_shows_them_all(worked_options, worked_candidates):
    options, spellings = paper_rows(paper_spellings(worked_options["p5"], worked_candidates["p5"], EXCLUDE), 3, BY_CANDIDATES)
    assert [(o["option"], o["text"]) for o in options] == [(1, "Ivy Chen"), (2, "Jo Kim")]
    assert [s["option"] for s in spellings] == [1, 2]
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
        shown_spellings([], show, rank_by)


def test_the_two_pairs_that_fit():
    assert show_problem("all", None) is None and show_problem(1, "candidates") is None and show_problem(40, "candidates") is None


def _rows(worked_options, worked_candidates):
    return paper_rows(paper_spellings(worked_options["p1"], worked_candidates["p1"], EXCLUDE), ALL, None)


@pytest.mark.parametrize("change, message", [
    (lambda o, s: o[1].update(option=3), "its options are numbered \\[1, 3, 3\\], not 1 to 3"),
    (lambda o, s: o[0].update(text="", names=[""]), "option 1: its name is empty"),
    (lambda o, s: o[0].update(text="Ann  Lee", names=["Ann  Lee"]), "option 1: its name 'Ann  Lee' is not on one line"),
    (lambda o, s: o[0].update(text="Ann\nLee", names=["Ann\nLee"]), "is not on one line"),
    (lambda o, s: o[0].update(text=" Ann Lee", names=[" Ann Lee"]), "is not on one line"),
    (lambda o, s: o[0].update(text="Ann Lee.", names=["Ann Lee."]), "without a final full stop"),
    (lambda o, s: o[0].update(text="Ann Lee; Bo Park", names=["Ann Lee; Bo Park"]), "holds ';', which separates the names"),
    (lambda o, s: o[0].update(text="Lee;Ann", names=["Lee;Ann"]), "holds ';'"),
    (lambda o, s: o[0].update(names=["Ann Lee", "Bo Park"]), "option 1: its names \\['Ann Lee', 'Bo Park'\\] are not its one name"),
    (lambda o, s: o[2].update(text="Ann Lee", names=["Ann Lee"]), "two options show the same text 'Ann Lee'"),
    (lambda o, s: o[2].update(spelling=0), "two options are the same spelling 0"),
    (lambda o, s: s[2].update(spelling=1), "two spelling rows are the same spelling 1"),
    (lambda o, s: s[2].update(rank=2), "its spellings have the ranks \\[1, 2, 2\\], not 1 to 3"),
    (lambda o, s: s[0].update(option=None), "the option numbers of its spellings are not the numbers of its options"),
    (lambda o, s: s[0].update(option=2), "the option numbers of its spellings"),
    (lambda o, s: o.pop(), "the option numbers of its spellings")])
def test_rows_that_must_not_be_written_are_refused(worked_options, worked_candidates, change, message):
    options, spellings = _rows(worked_options, worked_candidates)
    check_rows("p1", options, spellings)                                 # as built: fine
    change(options, spellings)
    with pytest.raises(ValueError, match="paper p1: .*" + message):
        check_rows("p1", options, spellings)


def test_a_name_of_dots_only_is_shown_as_the_lists_run_wrote_it():
    """numbered.one_line keeps a "name" of dots only as written, so the check lets it pass as the lists run's does."""
    options, spellings = paper_rows(spell([{"option": 1, "names": ["..."], "members": [0]}]), ALL, None)
    check_rows("p", options, spellings)


def test_a_member_s_spelling_with_an_excluded_flag_stays_out():
    """Code review of 2026-12-09: the lists step flags a list by its shown names only, so a non-shown member's flagged
    name would reach the names question. Each member spelling is flagged alone and kept out like a flagged list:
    "Takashi Kato¹" (digit), "Takashi Katо" with a Cyrillic о (non_latin), "Shigeo Asano†" (symbol), "Takashi Kato,
    Jr" (comma_in_name), "Kato" (one_token_name). The plain spellings of the same members stay."""
    rows = [{"option": 1, "names": ["Takashi Kato", "Shigeo Asano"], "members": [1, 18, 22, 28, 30], "shown": 1}]
    written = {1: ["Takashi Kato", "Shigeo Asano"], 18: ["Takashi Kato\u00b9", "Shigeo Asano"],
               22: ["Takashi Kat\u043e", "Shigeo Asano\u2020"], 28: ["Takashi Kato, Jr", "Teruhiko Kato"],
               30: ["Kato", "Shigeo Asano"]}
    candidates = [{"candidate": c, "names": n} for c, n in sorted(written.items())]
    assert [s["name"] for s in paper_spellings(rows, candidates, EXCLUDE)] == ["Takashi Kato", "Shigeo Asano", "Teruhiko Kato"]
    assert [s["name"] for s in paper_spellings(rows, candidates, ())] == [       # no flag excluded: every spelling
        "Takashi Kato", "Shigeo Asano", "Takashi Kato\u00b9", "Takashi Kat\u043e", "Shigeo Asano\u2020", "Takashi Kato, Jr",
        "Teruhiko Kato", "Kato"]
    assert [flagged_spelling(n, EXCLUDE) for n in ("Takashi Kato", "Takashi Kato\u00b9", "Takashi Kat\u043e",
                                                   "Shigeo Asano\u2020", "Takashi Kato, Jr", "Kato")] == [False] + [True] * 5
    assert not flagged_spelling("Kato", ("digit",))                    # only the flags the lists run excluded
