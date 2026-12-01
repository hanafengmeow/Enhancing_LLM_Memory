"""lists.py, the list rule's worked example: answers that name the same people are one list whatever the order or the
spelling, two names of one person in one answer stay two, an answer without names is in no list, lists and people are
numbered in the order first written, a list is shown as its stopped answer written most often and never as a cut one
while a stopped one exists, and an option is the names on one line joined by ", "."""

from shared_core.authorship.lists import SHOWN_JOIN, group_answers, option_text

STOP, CUT = "stop", "length"

ANSWERS = [("Gary T. Horowitz; Veronika E. Hubeny", STOP), ("V. Hubeny; G. Horowitz", STOP),
           ("Gabor Kunstatter; James Louko", STOP), ("I could not find a paper with this title.", STOP),
           ("Xiaoyan Zhang; Xinyi Zhang", STOP), ("Horowitz G; Hubeny V", STOP), ("", STOP), ("Xiaoyan Zhang", STOP)]


def test_the_worked_example():
    g = group_answers(ANSWERS)
    assert sorted(g) == ["lists", "names", "person_of"]
    assert g["names"] == [["Gary T. Horowitz", "Veronika E. Hubeny"], ["V. Hubeny", "G. Horowitz"],
                          ["Gabor Kunstatter", "James Louko"], [], ["Xiaoyan Zhang", "Xinyi Zhang"],
                          ["Horowitz G", "Hubeny V"], [], ["Xiaoyan Zhang"]]
    # another order ("V. Hubeny; G. Horowitz") and another spelling ("Horowitz G", surname first): the same people
    assert g["lists"][0] == {"people": [0, 1], "members": [0, 1, 5], "shown": 0,
                             "shown_text": "Gary T. Horowitz; Veronika E. Hubeny",       # 1 to 1 to 1: the earliest
                             "shown_names": ["Gary T. Horowitz", "Veronika E. Hubeny"]}
    assert [lst["members"] for lst in g["lists"]] == [[0, 1, 5], [2], [4], [7]]          # every named answer, once


def test_two_names_of_one_person_in_one_answer_stay_two():
    g = group_answers(ANSWERS)
    assert g["person_of"]["Xiaoyan Zhang"] == g["person_of"]["Xinyi Zhang"] == 4          # level 4: one person
    by_members = {tuple(lst["members"]): lst["people"] for lst in g["lists"]}
    assert by_members[(4,)] == [4, 4] and by_members[(7,)] == [4]                         # a multiset: two lists


def test_an_answer_without_names_is_in_no_list():
    g = group_answers(ANSWERS)
    assert g["names"][3] == [] and g["names"][6] == []                                    # a refusal, an empty text
    assert all(3 not in lst["members"] and 6 not in lst["members"] for lst in g["lists"])
    none = group_answers([("I could not find a paper with this title.", STOP), ("", STOP), (None, STOP)])
    assert none == {"names": [[], [], []], "person_of": {}, "lists": []}


def test_no_answers_give_no_names_people_or_lists():
    assert group_answers([]) == {"names": [], "person_of": {}, "lists": []}


def test_people_and_lists_are_numbered_in_the_order_first_written():
    g = group_answers(ANSWERS)
    assert g["person_of"] == {"Gary T. Horowitz": 0, "Veronika E. Hubeny": 1, "V. Hubeny": 1, "G. Horowitz": 0,
                              "Gabor Kunstatter": 2, "James Louko": 3, "Xiaoyan Zhang": 4, "Xinyi Zhang": 4,
                              "Horowitz G": 0, "Hubeny V": 1}
    assert list(g["person_of"]) == list(dict.fromkeys(n for names in g["names"] for n in names))
    assert [lst["people"] for lst in g["lists"]] == [[0, 1], [2, 3], [4, 4], [4]]
    # Hubeny written first: she is person 0, and the list's people stay sorted
    swapped = group_answers([("V. Hubeny; G. Horowitz", STOP), ("Gabor Kunstatter", STOP), ("Gary Horowitz", STOP)])
    assert swapped["person_of"] == {"V. Hubeny": 0, "G. Horowitz": 1, "Gabor Kunstatter": 2, "Gary Horowitz": 1}
    assert [(lst["people"], lst["members"]) for lst in swapped["lists"]] == [([0, 1], [0]), ([2], [1]), ([1], [2])]


def test_the_same_answer_written_again_is_one_list_with_every_place():
    g = group_answers([("G. Horowitz; V. Hubeny", STOP)] * 3)
    assert g["names"] == [["G. Horowitz", "V. Hubeny"]] * 3 and g["person_of"] == {"G. Horowitz": 0, "V. Hubeny": 1}
    assert g["lists"] == [{"people": [0, 1], "members": [0, 1, 2], "shown": 0, "shown_text": "G. Horowitz; V. Hubeny",
                           "shown_names": ["G. Horowitz", "V. Hubeny"]}]


def test_a_list_is_shown_as_its_stopped_answer_written_most_often_and_a_tie_goes_to_the_earliest():
    g = group_answers([("G. Horowitz; V. Hubeny", STOP), ("Gary Horowitz; Veronika Hubeny", STOP),
                       ("Gary Horowitz; Veronika Hubeny", STOP)])                         # later, but written twice
    assert g["lists"][0]["members"] == [0, 1, 2] and g["lists"][0]["shown"] == 1          # its first place
    assert g["lists"][0]["shown_text"] == "Gary Horowitz; Veronika Hubeny"
    assert g["lists"][0]["shown_names"] == ["Gary Horowitz", "Veronika Hubeny"]
    tie = group_answers([("V. Hubeny; G. Horowitz", STOP), ("Gary Horowitz; Veronika Hubeny", STOP),
                         ("Gary Horowitz; Veronika Hubeny", STOP), ("V. Hubeny; G. Horowitz", STOP)])   # 2 to 2
    assert tie["lists"][0]["shown"] == 0 and tie["lists"][0]["shown_text"] == "V. Hubeny; G. Horowitz"
    assert tie["lists"][0]["shown_names"] == ["V. Hubeny", "G. Horowitz"]                 # in the order written


def test_a_stopped_answer_is_shown_as_written():
    text = "The authors of the paper are:\n\nJames Louko; Don Ma."                        # words and line breaks kept
    g = group_answers([(text, STOP)])
    assert g["lists"][0]["shown_text"] == text and g["lists"][0]["shown_names"] == ["James Louko", "Don Ma."]


def test_a_cut_answer_is_never_shown_while_a_stopped_one_exists():
    cut = "Gary Horowitz; Veronika Hubeny; Gabor Kun"     # cut: its last name is dropped, so it joins the list
    g = group_answers([(cut, CUT), (cut, CUT), (cut, CUT), ("V. Hubeny; G. Horowitz", STOP)])
    assert g["names"][0] == ["Gary Horowitz", "Veronika Hubeny"]
    assert g["lists"] == [{"people": [0, 1], "members": [0, 1, 2, 3], "shown": 3,         # written once, 3 to 1
                           "shown_text": "V. Hubeny; G. Horowitz", "shown_names": ["V. Hubeny", "G. Horowitz"]}]


def test_a_list_of_cut_answers_only_is_shown_as_its_earliest_answers_names():
    g = group_answers([("The authors are:\n\nJames Louko; Don Ma; Gab", CUT), ("Don Ma; J. Louko; Gabor Kunst", CUT),
                       ("Don Ma; J. Louko; Gabor Kunst", CUT)])                           # later, written twice
    assert SHOWN_JOIN == "; "
    assert g["lists"] == [{"people": [0, 1], "members": [0, 1, 2], "shown": 0,            # the earliest, not the most
                           "shown_text": "James Louko; Don Ma",                           # no words, no "Gab"
                           "shown_names": ["James Louko", "Don Ma"]}]


def test_a_cut_answer_whose_only_name_is_the_cut_one_is_in_no_list():
    g = group_answers([("James Louko", CUT), ("James Louko; Don Ma", CUT)])
    assert g["names"] == [[], ["James Louko"]]
    assert [(lst["people"], lst["members"], lst["shown_text"]) for lst in g["lists"]] == [([0], [1], "James Louko")]


def test_an_option_is_the_names_on_one_line_joined_by_commas():
    assert option_text(["José Luis Reynoso", "Carlos Sáinz."]) == "José Luis Reynoso, Carlos Sáinz"   # no final "."
    assert option_text(["José Luis  Reynoso", "Carlos\nSáinz."]) == "José Luis Reynoso, Carlos Sáinz"
    assert option_text(["G. T. Horowitz"]) == "G. T. Horowitz"                            # the initials keep their dots
    assert option_text([]) == ""
    # a list shown by the list rule, written as an option
    shown = group_answers([("Gary T. Horowitz; Veronika E. Hubeny.", STOP)])["lists"][0]["shown_names"]
    assert option_text(shown) == "Gary T. Horowitz, Veronika E. Hubeny"


def test_unique_by_keeps_each_name_of_an_answer_once_before_the_people_are_told_apart():
    """starts_choice, 2026-12-01: with ``unique_by`` a name written again is dropped at its later places, where the
    same name is the same text under the given function (here: lower case), never the matcher's same person. The lists
    rest on what remains: a looping answer and the same list written once are one list; two spellings of one person
    stay two names; without ``unique_by`` nothing changes."""
    answers = [("G. Horowitz; V. Hubeny; G. Horowitz; V. Hubeny; G. Horowitz", STOP), ("G. Horowitz; V. Hubeny", STOP),
               ("G. Horowitz; Gary Horowitz; g. horowitz", STOP)]
    plain = group_answers(answers)
    assert [len(n) for n in plain["names"]] == [5, 2, 3] and len(plain["lists"]) == 3
    g = group_answers(answers, unique_by=str.lower)
    assert g["names"] == [["G. Horowitz", "V. Hubeny"], ["G. Horowitz", "V. Hubeny"], ["G. Horowitz", "Gary Horowitz"]]
    assert [(lst["members"], lst["shown_names"]) for lst in g["lists"]] == [
        ([0, 1], ["G. Horowitz", "V. Hubeny"]), ([2], ["G. Horowitz", "Gary Horowitz"])]
    assert g["lists"][1]["people"] == [0, 0]                                      # one person, two spellings: still two names
    assert group_answers([("C; A; B; A; C; D; A", STOP)], unique_by=str)["names"] == [["C", "A", "B", "D"]]
