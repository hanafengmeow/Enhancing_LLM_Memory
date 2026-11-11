"""grouping.py, the design's worked example: spellings of one person merge (the matcher, people.py), two names of one
person in one answer stay two, an answer without names gives no list, the numbers the ranking rules read, and the
shown text is never an answer cut at the token limit."""

import math

import pytest

from gen_select.group.grouping import group_paper


def _row(i, text, logp=None, finish="stop"):
    return {"sample_index": i, "text": text, "finish_reason": finish, "token_ids": [ord(c) for c in text],
            "token_logp": logp, "end_logp": None}


ROWS = [_row(0, "Gary T. Horowitz; Veronika E. Hubeny", [-1.0, -3.0]), _row(1, "G. Horowitz; V. Hubeny", [-2.0]),
        _row(2, "Gabor Kunstatter; James Louko", [-4.0]), _row(3, "I could not find a paper with this title.", [-1.0]),
        _row(4, "Xiaoyan Zhang; Xinyi Zhang", [-5.0, -7.0]), _row(5, "Horowitz G; Hubeny V", [-3.0])]


def test_the_worked_example():
    g = group_paper(ROWS, 6)
    assert g["no_name_samples"] == [3]
    people = {p["name"]: p for p in g["people"]}
    assert people["Gary T. Horowitz"]["spellings"] == {"Gary T. Horowitz": [0], "G. Horowitz": [1], "Horowitz G": [5]}
    by_samples = {tuple(lst["samples"]): lst for lst in g["lists"]}
    hh = by_samples[(0, 1, 5)]                            # "Horowitz G" written surname first: the same people
    assert hh["people"] == [0, 1] and hh["n_answers"] == 3 and hh["first_sample"] == 0
    assert hh["shown_text"] == "Gary T. Horowitz; Veronika E. Hubeny"           # 1 to 1 to 1: the earliest
    assert hh["name_frequency"] == pytest.approx(3 / 6) and hh["mean_logp"] == pytest.approx((-2.0 - 2.0 - 3.0) / 3)
    zz = by_samples[(4,)]
    assert zz["people"] == [4, 4] and zz["name_frequency"] == pytest.approx(1 / 6)   # one person, written twice
    # the total probability: the list's three answers are three texts, of total log p -4, -2 and -3
    assert hh["total_logp"] == pytest.approx(math.log(math.exp(-4.0) + math.exp(-2.0) + math.exp(-3.0)))
    assert zz["total_logp"] == pytest.approx(-12.0)
    # the people: Horowitz is named by answers 0, 1 and 5, as his list; Zhang twice in ONE answer counts once
    assert people["Gary T. Horowitz"]["n_answers"] == 3 and people["Xiaoyan Zhang"]["n_answers"] == 1
    assert people["Gary T. Horowitz"]["total_logp"] == pytest.approx(hh["total_logp"])
    assert people["Xiaoyan Zhang"]["total_logp"] == pytest.approx(-12.0)


def test_a_person_of_several_lists_adds_the_answers_of_all_of_them_and_a_repeated_answer_counts_once():
    rows = [_row(0, "A. One; B. Two", [-3.0]), _row(1, "A. One; C. Three", [-5.0]), _row(2, "A. One; B. Two", [-3.0]),
            _row(3, "D. Four", [-1.0])]
    g = group_paper(rows, 4)
    people = {p["name"]: p for p in g["people"]}
    assert people["A. One"]["n_answers"] == 3                                 # the count rule counts the repeat
    assert people["A. One"]["total_logp"] == pytest.approx(math.log(math.exp(-3.0) + math.exp(-5.0)))   # not twice -3
    assert people["B. Two"]["n_answers"] == 2 and people["B. Two"]["total_logp"] == pytest.approx(-3.0)
    assert {tuple(lst["samples"]): lst["total_logp"] for lst in g["lists"]}[(0, 2)] == pytest.approx(-3.0)


def test_only_the_first_k_answers_count_and_a_missing_log_p_gives_null():
    g = group_paper([{**r, "token_logp": None} for r in ROWS], 2)
    assert [lst["samples"] for lst in g["lists"]] == [[0, 1]] and g["lists"][0]["mean_logp"] is None
    assert g["lists"][0]["total_logp"] is None and all(p["total_logp"] is None for p in g["people"])
    assert [p["n_answers"] for p in g["people"]] == [2, 2]                    # the count needs no log p


def test_the_order_of_the_names_does_not_make_another_list():
    g = group_paper([_row(0, "G. Horowitz; V. Hubeny"), _row(1, "V. Hubeny; G. Horowitz")], 2)
    assert [lst["samples"] for lst in g["lists"]] == [[0, 1]]


def test_the_shown_text_is_never_an_answer_cut_at_the_token_limit():
    cut = "Gary Horowitz; Veronika Hubeny; Gabor Kun"     # cut: its last name is dropped, so it joins the list
    g = group_paper([_row(0, cut, finish="length"), _row(1, cut, finish="length"), _row(2, "G. Horowitz; V. Hubeny"),
                     _row(3, "James Louko; Don Ma", finish="length")], 4)
    shown = {tuple(lst["samples"]): lst["shown_text"] for lst in g["lists"]}
    assert shown[(0, 1, 2)] == "G. Horowitz; V. Hubeny"          # written once, but the only answer that stopped
    assert shown[(3,)] == "James Louko"                           # every answer cut: its names, the cut one left out


def test_the_shown_text_is_the_stopped_text_written_most_often_and_all_cut_takes_the_earliest():
    g = group_paper([_row(0, "G. Horowitz; V. Hubeny"), _row(1, "Gary Horowitz; Veronika Hubeny"),
                     _row(2, "Gary Horowitz; Veronika Hubeny"),                          # later, but written twice
                     _row(3, "James Louko; Don Ma", finish="length"),
                     _row(4, "J. Louko; Don Ma", finish="length")], 5)                   # cut, other spellings
    shown = {tuple(lst["samples"]): lst["shown_text"] for lst in g["lists"]}
    assert shown[(0, 1, 2)] == "Gary Horowitz; Veronika Hubeny"
    assert shown[(3, 4)] == "James Louko"                         # the earliest cut answer's names, not "J. Louko"
