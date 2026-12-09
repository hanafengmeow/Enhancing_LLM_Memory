"""scoring.py: the two scores on the design's examples and on the data's traps (dataset_facts.md)."""

import pytest

from popqa.evaluate.scoring import clean_golds, first_answer, is_refusal, main_correct, strict_correct


def test_gold_strings_are_cleaned():
    assert clean_golds(["", "Hiligaynon", "tl‏", " Richard  Babington ", "tl"]) == ["Hiligaynon", "tl", "Richard Babington"]


@pytest.mark.parametrize("reply,golds,main,strict", [
    ("Charles Pergler was born in Vienna, Austria.", ["Vienna"], True, True),
    ("Viennese", ["Vienna"], False, False),
    ("It is in Pakistan.", ["IN", "India"], True, False),            # the trap of short gold strings
    ("India", ["IN", "India"], True, True),
    ("IN", ["IN"], True, True),
    ("I don't know.", ["W", "Wales"], True, False),                  # a refusal matching by chance on main
    ("none", ["no", "Norway"], True, False),
    ("politician; lawyer", ["lawyer"], True, False),                 # strict reads the first answer only
    ("A: politician.", ["politician"], True, True),
    ("Warner Bros.", ["Warner Bros."], True, True),                  # a gold ending in a full stop
    ("polit", ["polit."], False, True),                              # ... matched without its full stop on strict
    ("U.S.S.R.", ["U.S."], True, False),                             # ... but only as the whole answer (main is a substring rule)
    ("Mexico, but it can vary", ["Can."], False, False),
    ("Tex Avery", ["Tex."], False, False),
    ("ROCK MUSIC", ["Rock music"], False, True),                     # main tries as written, lower, capitalised only
    ("\n\nParis\nmore", ["Paris"], True, True),
    ("Lyon\nParis", ["Paris"], False, False),                        # only the first line counts
    ("anything", ["", "Kinaray-A"], False, False),                   # an empty gold string accepts nothing
])
def test_the_two_scores(reply, golds, main, strict):
    assert (main_correct(reply, golds), strict_correct(reply, golds)) == (main, strict)


def test_first_answer_and_refusal():
    assert first_answer("A: Rock; Pop\nmore") == "Rock" and first_answer("Paris.") == "Paris."
    assert is_refusal("None") and is_refusal("I cannot answer that question.") and not is_refusal("Nonesuch Records")
