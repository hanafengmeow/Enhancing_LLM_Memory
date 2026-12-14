"""scoring.py: Mallen's rule, the only score (the user, 2026-12-14), on the design's examples and on the data's traps
(dataset_facts.md)."""

import pytest

from popqa.evaluate import scoring
from popqa.evaluate.scoring import clean_golds, is_refusal, main_correct


def test_gold_strings_are_cleaned():
    assert clean_golds(["", "Hiligaynon", "tl\u200f", " Richard  Babington ", "tl"]) == ["Hiligaynon", "tl", "Richard Babington"]


@pytest.mark.parametrize("reply,golds,main", [
    ("Charles Pergler was born in Vienna, Austria.", ["Vienna"], True),
    ("I think the capital of France is Paris.", ["Paris"], True),       # a full sentence counts, as the prior work scores it
    ("Viennese", ["Vienna"], False),
    ("It is in Pakistan.", ["IN", "India"], True),                      # a short gold string matches by chance, as in the prior work
    ("I don't know.", ["W", "Wales"], True),                            # so does a refusal
    ("politician; lawyer", ["lawyer"], True),                           # any part of the first line counts
    ("Rochester, New York", ["New York"], True),                        # containment, not equality
    ("U.S.S.R.", ["U.S."], True),
    ("ROCK MUSIC", ["Rock music"], False),                              # tried as written, lower, capitalised only
    ("\n\nParis\nmore", ["Paris"], True),
    ("Lyon\nParis", ["Paris"], False),                                 # only the first line counts
    ("anything", ["", "Kinaray-A"], False),                             # an empty gold string accepts nothing
])
def test_mallen_s_rule(reply, golds, main):
    assert main_correct(reply, golds) == main


def test_only_mallen_s_rule_is_left():
    """The user, 2026-12-14: score as the original authors do; the strict score of 2026-12-09 is gone."""
    assert not hasattr(scoring, "strict_correct") and not hasattr(scoring, "first_answer")


def test_refusal():
    assert is_refusal("None") and is_refusal("I cannot answer that question.") and not is_refusal("Nonesuch Records")
