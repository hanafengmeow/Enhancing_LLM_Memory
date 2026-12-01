"""One paper's options: what enters, how the lists are numbered and shown, the format flags, and the checks that
refuse an option that must never reach a question (a wrong number, a stray space or character)."""

import copy

import pytest

from starts_choice.lists.options import check_options, flags_of, has_invisible, paper_options, text_problem, used_text, visible

KEEP = ("names", "names_plus_text")


def cands(*texts, finish="stop"):
    return [{"text": t, "finish_reason": finish} for t in texts]


def test_a_candidate_enters_with_its_text_or_with_the_names_the_judge_read():
    assert used_text("names", "Ann Lee; Bo Park", None, KEEP) == "Ann Lee; Bo Park"
    assert used_text("names_plus_text", "The authors are: Ann Lee; Bo Park.", ["Ann Lee", "Bo Park"], KEEP) == "Ann Lee; Bo Park"
    assert used_text("no_names", "No authors found.", None, KEEP) is None and used_text("broken", "S. S. S.", None, KEEP) is None
    assert used_text("names_plus_text", "x", ["Ann Lee"], ("names",)) is None            # a label that is not kept
    with pytest.raises(ValueError, match="no rule"):
        used_text("broken", "S. S.", None, ("broken",))


def test_the_list_word_and_after_a_semicolon_is_no_part_of_a_name():
    """Found in the first trial run on all papers: "A; B; and C" gave the name "and C", a person of its own, so the
    list was another option than "A; B; C" (394 options). The word is taken out before the names are read; a first
    name that starts with those letters stays."""
    assert used_text("names", "Ann Lee; Bo Park; and Cy Diaz", None, KEEP) == "Ann Lee; Bo Park; Cy Diaz"
    assert used_text("names", "Ann Lee;AND  Cy Diaz", None, KEEP) == "Ann Lee; Cy Diaz"
    assert used_text("names", "Ann Lee *;* Bo Park *;* and Cy Diaz.", None, KEEP) == "Ann Lee *;* Bo Park *; Cy Diaz."    # a real answer
    for kept in ("Ann Lee; Bo Park;\n\nand the list goes on", "Ann Lee; and\n\nBo Park", "Ann Lee; andBo Park",
                 "Len Bass; Paul Clements;\nAnd I am not sure about this list.", "Ann Lee;\nand Bo Park", "Ann Lee; \n and \n Bo Park"):
        assert used_text("names", kept, None, KEEP) == kept          # never across an empty line; a line that starts with the
        #                                                              word is left alone (a remark: code review); "and" needs white space after it
    assert used_text("names", "Ann Lee; and\nBo Park", None, KEEP) == "Ann Lee; Bo Park"       # the item on the next line
    rows, options, flagged = paper_options(cands("Ann Lee;\nand Bo Park"), ["names"], [None], KEEP, ("and_word",))
    assert options == [] and [f["flags"] for f in flagged] == [["and_word"]]                    # left alone, and marked
    rows, options, _ = paper_options(cands("Ann Lee; and\nBo Park"), ["names"], [None], KEEP, ("and_word",))
    assert [(o["text"], o["flags"]) for o in options] == [("Ann Lee, Bo Park", [])]
    assert used_text("names", "Andy Lee; Andrea Park; Anders And", None, KEEP) == "Andy Lee; Andrea Park; Anders And"
    assert used_text("names_plus_text", "x", ["Ann Lee", "and Cy Diaz"], KEEP) == "Ann Lee; Cy Diaz"
    rows, options, _ = paper_options(cands("Ann Lee; Bo Park; and Cy Diaz", "Ann Lee; Bo Park; Cy Diaz"), ["names"] * 2, [None] * 2, KEEP, ())
    assert [(o["text"], o["members"], o["flags"]) for o in options] == [("Ann Lee, Bo Park, Cy Diaz", [0, 1], [])]
    check_options("p", options, [], ())


def test_a_list_written_one_name_a_line_is_read_name_by_name():
    """Code review LISTS-1: the line breaks of a kept text reach the scores' splitter as written. A list with a name a
    line and no semicolon is three people (made a space, it was one person, "Len Bass Paul Clements Rick Kazman", and
    passed every check); a remark after an empty line is still cut off; a backspace inside such a list is taken out
    without joining the lines."""
    rows, options, _ = paper_options(cands("Len Bass\nPaul Clements\nRick Kazman", "Len Bass; Paul Clements; Rick Kazman",
                                        "Len Bass \x08\nPaul Clements \x08\nRick Kazman"), ["names"] * 3, [None] * 3, KEEP, ())
    assert [(o["text"], o["names"], o["members"]) for o in options] == [
        ("Len Bass, Paul Clements, Rick Kazman", ["Len Bass", "Paul Clements", "Rick Kazman"], [0, 1, 2])]
    assert rows[0]["names"] == ["Len Bass", "Paul Clements", "Rick Kazman"] and rows[0]["used_text"] == "Len Bass\nPaul Clements\nRick Kazman"
    check_options("p", options, [], ())
    rows, options, _ = paper_options(cands("Len Bass; Paul Clements\n\nNote: this is a guess"), ["names"], [None], KEEP, ())
    assert [o["text"] for o in options] == ["Len Bass, Paul Clements"]


def test_the_same_people_are_one_option_numbered_in_the_order_first_written():
    """The design's worked example: three ways of writing the same three people are one option, shown as the answer
    written most often; a list with one more person is another option. Numbers run from 1 in the order first written."""
    rows, options, _ = paper_options(
        cands("Len Bass; Paul Clements; Rick Kazman", "Leonard Bass; Paul C. Clements; Rick Kazman",
              "Peter E. Seacord; Len Bass; Paul Clements; Rick Kazman", "Paul Clements; Len Bass; Rick Kazman",
              "Len Bass; Paul Clements; Rick Kazman"),
        ["names"] * 5, [None] * 5, KEEP, ())
    assert [(o["option"], o["text"], o["members"], o["shown"]) for o in options] == [
        (1, "Len Bass, Paul Clements, Rick Kazman", [0, 1, 3, 4], 0),
        (2, "Peter E. Seacord, Len Bass, Paul Clements, Rick Kazman", [2], 2)]
    assert [r["option"] for r in rows] == [1, 1, 2, 1, 1] and all(r["kept"] for r in rows)
    assert options[0]["names"] == ["Len Bass", "Paul Clements", "Rick Kazman"] and options[0]["flags"] == []
    check_options("p", options, [], ())


def test_what_the_judge_did_not_read_as_names_is_in_no_option():
    rows, options, _ = paper_options(
        cands("Ann Lee; Bo Park", "No authors found.", "The authors of the paper are: Ann Lee; Bo Park.", "S. S. S. S.", "Cy Diaz"),
        ["names", "no_names", "names_plus_text", "broken", "names"], [None, None, ["Ann Lee", "Bo Park"], None, None], KEEP, ())
    assert [(r["kept"], r["used_text"], r["option"], r["out"]) for r in rows] == [
        (True, "Ann Lee; Bo Park", 1, None), (False, None, None, "label"), (True, "Ann Lee; Bo Park", 1, None),
        (False, None, None, "label"), (True, "Cy Diaz", 2, None)]
    assert [(o["option"], o["text"], o["members"]) for o in options] == [(1, "Ann Lee, Bo Park", [0, 2]), (2, "Cy Diaz", [4])]
    assert rows[1]["names"] == [] and rows[2]["names"] == ["Ann Lee", "Bo Park"]
    check_options("p", options, [], ())
    rows, options, _ = paper_options(cands("Ann Lee", "x: Bo Park"), ["names", "names_plus_text"], [None, ["Bo Park"]], ("names",), ())
    assert [(r["option"], r["out"]) for r in rows] == [(1, None), (None, "label")] and len(options) == 1    # only names kept


ALL_FLAGS = ("one_token_name", "initials_only_name", "no_letter_name", "comma_in_name", "and_word", "digit", "symbol",
             "non_latin", "invisible_removed")


def test_a_flagged_list_is_no_option_and_the_options_are_numbered_over_the_rest():
    """The user, 2026-12-01: "带标记的先不进数据集". Lists with an excluded flag go to the flagged rows with their flags
    (nothing is deleted); the options are numbered 1, 2, ... over the plain lists, in the order first written; each
    candidate says why it is in no option."""
    args = (cands("Ann Lee; Bo Park", "Zhang; Wang", "Cy Diaz (ed.)", "Di Evans", ";", "None", "Leung, T. C; Wong, C. N"),
            ["names"] * 5 + ["no_names", "names"], [None] * 7, KEEP)
    rows, options, flagged = paper_options(*args, ALL_FLAGS)
    assert [(o["option"], o["text"], o["members"], o["flags"]) for o in options] == [
        (1, "Ann Lee, Bo Park", [0], []), (2, "Di Evans", [3], [])]
    assert [(f["text"], f["members"], f["flags"]) for f in flagged] == [
        ("Zhang, Wang", [1], ["one_token_name"]), ("Cy Diaz (ed.)", [2], ["symbol"]),
        ("Leung, T. C, Wong, C. N", [6], ["one_token_name", "initials_only_name"])]
    assert all("option" not in f for f in flagged)
    assert [(r["option"], r["out"]) for r in rows] == [(1, None), (None, "flagged"), (None, "flagged"), (2, None),
                                                       (None, "no_name"), (None, "label"), (None, "flagged")]
    check_options("p", options, flagged, ALL_FLAGS)
    rows, options, flagged = paper_options(*args, ("symbol",))                    # only one flag excluded
    assert [(o["option"], o["text"], o["flags"]) for o in options] == [
        (1, "Ann Lee, Bo Park", []), (2, "Zhang, Wang", ["one_token_name"]), (3, "Di Evans", []),
        (4, "Leung, T. C, Wong, C. N", ["one_token_name", "initials_only_name"])]
    assert [f["text"] for f in flagged] == ["Cy Diaz (ed.)"]
    check_options("p", options, flagged, ("symbol",))
    rows, options, flagged = paper_options(cands("Zhang; Wang", "Cy Diaz (ed.)"), ["names"] * 2, [None] * 2, KEEP, ALL_FLAGS)
    assert options == [] and len(flagged) == 2 and [r["out"] for r in rows] == ["flagged", "flagged"]      # a paper may end with none
    check_options("p", options, flagged, ALL_FLAGS)


def test_a_name_written_more_than_once_is_kept_once():
    """The user, 2026-12-01: "去重". A real answer of the run: "D. S. Kim; J. H. Kim; S. H. Park; J. H. Lee; S. J.
    Hwang; J. H. Kim; Y. S. Kang; J. H. Kim; ..." names six people; the option shows each once, at its first place, and
    says how many names were taken out. The candidate's own names stay as read, repeats included."""
    loop = "D. S. Kim; J. H. Kim; S. H. Park; J. H. Lee; S. J. Hwang; J. H. Kim; Y. S. Kang; J. H. Kim; J. H. Lee; S. J. Hwang"
    rows, options, flagged = paper_options(cands(loop), ["names"], [None], KEEP, ALL_FLAGS)
    assert [(o["text"], o["repeats_removed"], o["flags"]) for o in options] == [
        ("D. S. Kim, J. H. Kim, S. H. Park, J. H. Lee, S. J. Hwang, Y. S. Kang", 4, [])] and flagged == []
    assert len(rows[0]["names"]) == 10 and rows[0]["option"] == 1
    check_options("p", options, flagged, ALL_FLAGS)


def test_a_looping_answer_and_the_same_list_written_once_are_one_option():
    """The repeats go before the lists are formed: "Cy Diaz; Bo Park; Cy Diaz" and "Bo Park; Cy Diaz" name the same two
    people, one option, shown as the list's earliest answer; a loop of one name and that name alone are one option
    too. An answer cut at the token limit loses its last name first."""
    rows, options, _ = paper_options(cands("Cy Diaz; Bo Park; Cy Diaz", "Bo Park; Cy Diaz", "Ann Lee; Ann Lee; Ann Lee", "Ann Lee"),
                                     ["names"] * 4, [None] * 4, KEEP, ALL_FLAGS)
    assert [(o["option"], o["text"], o["members"], o["shown"], o["repeats_removed"]) for o in options] == [
        (1, "Cy Diaz, Bo Park", [0, 1], 0, 1), (2, "Ann Lee", [2, 3], 2, 2)]
    assert [r["option"] for r in rows] == [1, 1, 2, 2] and rows[2]["names"] == ["Ann Lee"] * 3      # as read, repeats included
    check_options("p", options, (), ALL_FLAGS)
    rows, options, _ = paper_options(cands("Cy Diaz; Bo Park; Cy Diaz", "Ann Lee; Ann Lee; Ann L", finish="length"),
                                     ["names"] * 2, [None] * 2, KEEP, ALL_FLAGS)
    assert [(o["text"], o["repeats_removed"]) for o in options] == [("Cy Diaz, Bo Park", 0), ("Ann Lee", 1)]   # each cut answer lost its last name


def test_only_the_same_text_is_the_same_name():
    """Code review LISTS-6, the user 2026-12-01 ("规则一"). The matcher takes a surname and a first initial for one
    person: grouped by that, "J. H. Kim; J. S. Kim; Ann Lee" vanished into "J. H. Kim; Ann Lee" and its third name was
    lost. A name is a repeat only when its text is the same once on one line (spaces, a final full stop): the two lists
    are two options, and two spellings of one person stay two names of an option."""
    rows, options, _ = paper_options(
        cands("J. H. Kim; Ann Lee", "J. H. Kim; J. S. Kim; Ann Lee", "Len Bass; L. Bass; Paul Clements",
              "Ann  Lee; Ann Lee.; Bo Park"), ["names"] * 4, [None] * 4, KEEP, ALL_FLAGS)
    assert [(o["option"], o["text"], o["members"], o["repeats_removed"]) for o in options] == [
        (1, "J. H. Kim, Ann Lee", [0], 0), (2, "J. H. Kim, J. S. Kim, Ann Lee", [1], 0),
        (3, "Len Bass, L. Bass, Paul Clements", [2], 0), (4, "Ann Lee, Bo Park", [3], 1)]
    assert len(options[1]["people"]) == 3 and len(options[2]["people"]) == 3            # one number per name of the list
    check_options("p", options, (), ALL_FLAGS)


def test_an_option_with_a_name_twice_is_refused():
    rows, options, _ = paper_options(cands("Ann Lee; Bo Park"), ["names"], [None], KEEP, ())
    options[0].update(names=["Ann Lee", "Ann Lee"], text="Ann Lee, Ann Lee")
    with pytest.raises(ValueError, match="paper p: option 1: a name is written twice in 'Ann Lee, Ann Lee'"):
        check_options("p", options, [], ())


def test_the_checks_know_which_lists_are_options():
    args = (cands("Ann Lee; Bo Park", "Zhang; Wang"), ["names"] * 2, [None] * 2, KEEP)
    rows, options, flagged = paper_options(*args, ALL_FLAGS)
    with pytest.raises(ValueError, match="the flagged list of candidate 1: its flags \\['one_token_name'\\] do not fit the excluded flags \\[\\]"):
        check_options("p", options, flagged, ())
    rows, options, flagged = paper_options(*args, ())
    with pytest.raises(ValueError, match="option 2: its flags \\['one_token_name'\\] do not fit"):
        check_options("p", options, flagged, ALL_FLAGS)
    rows, options, flagged = paper_options(*args, ALL_FLAGS)
    flagged[0]["text"] = "Zhang,  Wang"
    with pytest.raises(ValueError, match="the flagged list of candidate 1: its text 'Zhang,  Wang': two spaces"):
        check_options("p", options, flagged, ALL_FLAGS)


def test_a_paper_without_a_kept_candidate_has_no_option():
    rows, options, _ = paper_options(cands("None", ";"), ["no_names", "broken"], [None, None], KEEP, ())
    assert options == [] and [r["option"] for r in rows] == [None, None]
    check_options("p", options, [], ())


def test_a_cut_answer_loses_its_last_name_and_is_shown_by_its_names():
    """The scores' rule: the last name of an answer cut at the token limit is dropped; the option shows the rest."""
    rows, options, _ = paper_options(cands("Ann Lee; Bo Park; Cy Di", finish="length"), ["names"], [None], KEEP, ())
    assert options[0]["text"] == "Ann Lee, Bo Park" and rows[0]["names"] == ["Ann Lee", "Bo Park"]


def test_the_names_the_judge_read_are_all_kept_when_the_answer_was_cut():
    """Code review LISTS-2, the user 2026-12-01 ("截断的保留最后一个名字"): a names_plus_text candidate enters with the
    names the judge read out. They are complete names, and the cut often fell in the words after them, so none is
    dropped; the candidate still says that its answer was cut."""
    rows, options, _ = paper_options(
        cands("The authors of the paper are: Ann Lee; Bo Park; Cy Diaz. They wrote it in", finish="length"),
        ["names_plus_text"], [["Ann Lee", "Bo Park", "Cy Diaz"]], KEEP, ())
    assert options[0]["text"] == "Ann Lee, Bo Park, Cy Diaz" and rows[0]["names"] == ["Ann Lee", "Bo Park", "Cy Diaz"]
    assert rows[0]["finish_reason"] == "length"
    check_options("p", options, [], ())


@pytest.mark.parametrize("written, shown", [
    ("Ann  Lee;Bo Park", "Ann Lee, Bo Park"),                       # two spaces, no space after the separator
    (" Ann Lee ; Bo Park. ", "Ann Lee, Bo Park"),                   # spaces at the ends, a final full stop
    ("Ann\nLee; Bo\tPark", "Ann Lee, Bo Park"),                     # a line break and a tab inside names
    ("Ann\u2028Lee; Bo\u00a0Park", "Ann Lee, Bo Park"),             # a line separator, a no-break space
    ("Ann\u200b Lee; \ufeffBo Park", "Ann Lee, Bo Park"),           # a zero-width space, a byte order mark
    ("Ann Lee;; Bo Park;", "Ann Lee, Bo Park"),                     # empty items
    ("Ann \x08; Lee \x08; and \x08; Bo Park", "Ann, Lee, Bo Park")])   # a backspace after every item (a real answer of the run)
def test_no_stray_space_or_invisible_character_reaches_an_option(written, shown):
    """The user, 2026-11-30: no extra symbol or space in an option. However a list was written, the option holds the
    names with single spaces, joined by ', ', and passes the checks."""
    rows, options, _ = paper_options(cands(written), ["names"], [None], KEEP, ())
    assert [o["text"] for o in options] == [shown] and options[0]["names"] == shown.split(", ")
    check_options("p", options, [], ())
    assert ("invisible_removed" in options[0]["flags"]) == any(ch in written for ch in "\u200b\ufeff\x08")


def test_invisible_characters_are_taken_out_before_the_names_are_read_and_the_text_check():
    assert visible("Ann\u200b Lee \x08; Bo\nPark\t;\ufeffCy") == "Ann Lee ; Bo\nPark\t;Cy"            # white space stays as written
    assert visible("Jean-Pierre O'Neil; 李明") == "Jean-Pierre O'Neil; 李明"
    assert has_invisible("Ann\u200b Lee") and has_invisible("Ann \x08") and not has_invisible("Ann\nLee\t; Bo\u00a0Park")
    assert text_problem("Ann Lee, Bo Park") is None and text_problem("Søren Ørsted, José Núñez, 李明") is None
    for bad, why in [("", "empty"), (" Ann Lee", "at an end"), ("Ann Lee ", "at an end"), ("Ann  Lee", "two spaces"),
                     ("Ann\nLee", "U\\+000A"), ("Ann\tLee", "U\\+0009"), ("Ann\u00a0Lee", "U\\+00A0"), ("Ann\u200bLee", "U\\+200B"),
                     ("Ann\u2028Lee", "U\\+2028")]:
        import re
        assert re.search(why, text_problem(bad)), bad


@pytest.mark.parametrize("names, flags", [
    (["Ann Lee", "Bo Park"], []), (["M. A. K. L. D. Perera", "Jean-Pierre O'Neil", "Søren Ørsted"], []),
    (["Zhang", "Wang"], ["one_token_name"]), (["Ferraresi", "M. T."], ["one_token_name", "initials_only_name"]),
    (["Ann Lee", "..."], ["one_token_name", "no_letter_name"]), (["Li, B"], ["comma_in_name"]),
    (["Ann Lee", "Nucleic Acids Research 2018"], ["digit"]),
    (["Reza Khani", "and"], ["one_token_name", "and_word"]), (["Ann Lee", "and 107 others"], ["and_word", "digit"]),
    (["M.ª Teresa Sánchez", "José M.º Ruiz"], []), (["David L. WoodⅢ"], ["digit"]), (["Janusz A. Przyby³a"], ["digit"]),
    (["Ann Lee (editor)", "**Bo Park**"], ["symbol"]), (["Ann Lee", "李明"], ["one_token_name", "non_latin"]),
    (["<NAME>"], ["one_token_name", "symbol"])])
def test_the_format_flags_report_what_a_plain_name_list_does_not_hold(names, flags):
    assert flags_of(names, False) == flags
    assert flags_of(names, True) == [*flags, "invisible_removed"]


def _good():
    return paper_options(cands("Ann Lee; Bo Park", "Cy Diaz", "None"), ["names", "names", "no_names"], [None] * 3, KEEP, ())[:2]


@pytest.mark.parametrize("change, why", [
    (lambda r, o: o[1].update(option=3), "numbered \\[1, 3\\], not 1 to 2"),
    (lambda r, o: o[0].update(option=0), "numbered \\[0, 2\\]"),
    (lambda r, o: o[0].update(text=" Ann Lee, Bo Park"), "white space at an end"),
    (lambda r, o: o[0].update(text="Ann Lee,  Bo Park"), "two spaces in a row"),
    (lambda r, o: o[0].update(text="Ann Lee,\nBo Park"), "U\\+000A"),
    (lambda r, o: o[0].update(text=""), "empty"),
    (lambda r, o: o[0].update(names=["Ann Lee", ""]), "its name '': empty"),
    (lambda r, o: o[0].update(names=["Ann Lee", "Bo Park "]), "its name 'Bo Park ': white space at an end"),
    (lambda r, o: o[0].update(text="Ann Lee; Bo Park"), "not its names joined by ', '"),
    (lambda r, o: o[1].update(people=o[0]["people"]), "two lists hold the same people"),
    (lambda r, o: o[1].update(text=o[0]["text"], names=o[0]["names"]), "two options show the same text 'Ann Lee, Bo Park'"),
    ])
def test_an_option_that_must_not_be_written_is_refused(change, why):
    rows, options = _good()
    check_options("p", options, [], ())
    rows, options = copy.deepcopy(rows), copy.deepcopy(options)
    change(rows, options)
    with pytest.raises(ValueError, match=f"paper p: .*{why}"):
        check_options("p", options, [], ())
