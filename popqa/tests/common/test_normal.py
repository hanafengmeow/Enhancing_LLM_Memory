"""normal.py: the merge's normal form and the judge's whole-word check, on the design's examples."""

import pytest

from popqa.common.normal import normal_form, occurs_in


@pytest.mark.parametrize("text,want", [('"The Beatles."', "beatles"), ("the beatles", "beatles"),
                                       ("Washington, D.C.", "washington dc"), ("rock-and-roll", "rock and roll"),
                                       ("O’Neill", "oneill"), ("  Paris \n", "paris"), ("The", "the"),
                                       ("A", "a"), ("\U0001F3C8", ""), ("\uff30\uff41\uff52\uff49\uff53", "paris"),
                                       ("St. Louis", "st louis"), ("A. Lincoln", "a lincoln"), ("C++", "c++"), ("C#", "c#"),
                                       ("C", "c"), ("3.5", "3.5"), ("35", "35"), ("A: ?", "a"),
                                       ("A J Quinnell", "a j quinnell"), ("A. J. Quinnell", "a j quinnell"),
                                       ("A Tribe Called Quest", "tribe called quest"), ("the U.S.", "us"),
                                       ("U.S.", "us"), ("the U.A.E.", "uae"), ("UAE", "uae"), ("The 1975", "1975"),
                                       ("The 7 Samurai", "the 7 samurai")])
def test_normal_form(text, want):
    assert normal_form(text) == want


def test_equal_normal_forms_are_one_option():
    assert normal_form("United States") == normal_form("the United States.") != normal_form("United States of America")


@pytest.mark.parametrize("answer,text,want", [("Vienna", "Charles Pergler was born in Vienna, Austria.", True),
                                              ("Iran", "He is Iranian.", False), ("The Beatles", "It was the Beatles.", True),
                                              ("Beatles", "The Beatles", True), ("Washington DC", "Washington, D.C.", True),
                                              ("", "anything", False), ("\U0001F3C8", "\U0001F3C8 football", False),
                                              ("New York", "York", False), ("X", "He was born in Paris, France.", False),
                                              ("X Japan", "Japan", False), ("X-Men", "Men", False), ("x", "", False),
                                              ("X", "X Japan", True), ("The", "The Beatles", True)])
def test_occurs_in_as_whole_words(answer, text, want):
    assert occurs_in(answer, text) is want
