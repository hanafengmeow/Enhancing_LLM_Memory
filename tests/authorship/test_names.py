"""The name formatter, the list text and the author key (elm.authorship.names)."""

import pytest

from elm.authorship.metrics.recall import Scorer
from elm.authorship.names import (ET_AL, FORMAT, LIST_CAP, author_key, first_name_text, format_list, has_full_first_name,
                                  initial_surname, valid_key)


@pytest.mark.parametrize("name,expected", [
    ("Shelley Wu", "S. Wu"),
    ("P. Shaver", "P. Shaver"),
    ("A. D. de Weck", "A. de Weck"),                       # particles stay with the surname
    ("Alexander van Oudenaarden", "A. van Oudenaarden"),
    ("Priscilla Salles de Brito", "P. de Brito"),
    ("Jean-Pierre Dupont", "J. Dupont"),
    ("W.M. Lastname", "W. Lastname"),                      # joined initials, as the matcher reads them
    ("S L Sobolev", "S. Sobolev"),                         # initials without dots get one
    ("H.-P. Lee", "H. Lee"),
    ("Bo Chén", "B. Chén"),                                # the surname keeps its spelling
    ("Wagner Meira, Jr", "W. Meira"),
    ("M. García-Tasende,", "M. García-Tasende"),
    ("  Shelley   Wu ", "S. Wu"),
    ("Arndt", "Arndt"),                                    # a single token stays as it is
    ("van Oudenaarden", "van Oudenaarden"),                # a bare surname with a particle too
    ("MD Rausher", "MD Rausher"),                          # "MD" is read as a title: no first name
    ("De Wu", "D. Wu"),                                    # a capitalised "De" is a first name
])
def test_initial_surname(name, expected):
    assert initial_surname(name) == expected


def test_initial_surname_is_deterministic_and_stable():
    for name in ["Shelley Wu", "A. D. de Weck", "Arndt", "Jean-Pierre Dupont"]:
        once = initial_surname(name)
        assert once == initial_surname(name) == initial_surname(once)


def test_format_list():
    assert format_list(["S. Wu", "J. Park"]) == "S. Wu; J. Park"
    eight = [f"N{i}. Name{i}" for i in range(LIST_CAP)]
    assert format_list(eight) == "; ".join(eight) and ET_AL not in format_list(eight)
    assert format_list(eight + ["X. Extra"]) == "; ".join(eight) + "; " + ET_AL
    assert format_list(["A. One", "B. Two", "C. Three"], cap=2) == "A. One; B. Two; et al."
    assert format_list([]) == ""
    assert FORMAT == "initial_surname" and LIST_CAP == 8


def test_first_name_text_ends_with_a_semicolon_only_for_a_list_of_several():
    assert first_name_text("S. Wu", ["S. Wu", "J. Park"]) == "S. Wu;"             # the first name of a longer list
    assert first_name_text("X. Own", ["S. Wu", "J. Park", "K. Lee"]) == "X. Own;"
    assert first_name_text("S. Wu", ["S. Wu"]) == "S. Wu"                          # a one-author paper: the whole answer


def test_valid_key_rejects_a_key_without_letters():
    assert valid_key("wang_y") and valid_key("arndt_")
    assert not valid_key("") and not valid_key("_")
    assert [k for k in map(author_key, ["Yan Wang", "", " . ", "Plato"]) if valid_key(k)] == ["wang_y", "plato_"]


@pytest.mark.parametrize("name,full", [
    ("Shelley Wu", True), ("Jean-Pierre Dupont", True), ("Alexander van Oudenaarden", True), ("Wang, Yan", True),
    ("S. Wu", False), ("P. Shaver", False), ("W.M. Lastname", False), ("H.-P. Lee", False), ("S L Sobolev", False),
    ("A. D. de Weck", False), ("Arndt", False), ("MD Rausher", False), ("", False),
])
def test_has_full_first_name(name, full):
    assert has_full_first_name(name) is full


def test_author_key_is_surname_plus_first_initial():
    assert author_key("Yan Wang") == author_key("Y. Wang") == author_key("Wang, Yan") == "wang_y"
    assert author_key("A. D. de Weck") == author_key("Alain de Weck") == "weck_a"
    assert author_key("Bo Chén") == "chen_b"                       # unidecoded
    assert author_key("Jean-Pierre Dupont") == "dupont_j"
    assert author_key("Li Wang") != author_key("Yan Wang")
    assert author_key("Arndt") == "arndt_"                         # no first name: the whole text, no initial


@pytest.mark.parametrize("a,b,same", [
    ("Yan Wang", "Y. Wang", True),
    ("Shelley Wu", "S. Wu", True),
    ("A. D. de Weck", "Alain de Weck", True),
    ("Yan Wang", "Li Wang", False),
    ("Arndt", "K. Arndt", False),                                 # surname only: level 5, not a match
])
def test_author_key_agrees_with_the_matcher_at_level_4(a, b, same):
    assert (author_key(a) == author_key(b)) is same
    assert (Scorer().score([a], b)["m"] == 1) is same
