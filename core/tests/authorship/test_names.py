"""The name formatter, the list text and the author key (shared_core.authorship.names)."""

import pytest

from shared_core.authorship.metrics.recall import Scorer  # noqa: E402
from shared_core.common.config import load_config  # noqa: E402
from shared_core.authorship.names import ET_AL, FORMAT, LIST_CAP, OWN_NAME_MAX_WORDS, SEPARATOR, author_key, author_keys, cap_words, first_name_text, format_list, has_full_first_name, initial_surname, initial_surnames, scored_names, shown_key, shown_names, valid_key  # noqa: E402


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


def test_initial_surnames_formats_a_whole_list_in_order_and_uncapped():
    authors = ["Shelley Wu", "A. D. de Weck", "Arndt"] + [f"Ann Name{i}" for i in range(LIST_CAP)]
    assert initial_surnames(authors) == ["S. Wu", "A. de Weck", "Arndt"] + [f"A. Name{i}" for i in range(LIST_CAP)]
    assert initial_surnames([]) == []


def test_the_two_caps_come_from_base_yaml():
    cfg = load_config()
    assert LIST_CAP == cfg["prepare"]["list_cap"] == 8 and OWN_NAME_MAX_WORDS == cfg["filter"]["own_name_max_words"] == 6


def test_format_list():
    assert format_list(["S. Wu", "J. Park"]) == "S. Wu; J. Park"
    eight = [f"N{i}. Name{i}" for i in range(LIST_CAP)]
    assert format_list(eight) == "; ".join(eight) and ET_AL not in format_list(eight)
    assert format_list(eight + ["X. Extra"]) == "; ".join(eight) + "; " + ET_AL
    assert format_list(["A. One", "B. Two", "C. Three"], cap=2) == "A. One; B. Two; et al."
    assert format_list([]) == ""
    assert FORMAT == "initial_surname" and LIST_CAP == 8


def test_scored_names_are_the_first_eight_never_et_al():
    nine = [f"N{i}" for i in range(9)]
    assert scored_names(nine) == nine[:8] and scored_names(nine[:3]) == nine[:3] and scored_names([]) == []
    assert scored_names([-1.0] * 9) == [-1.0] * 8                                  # the same rule on per-name values
    assert ET_AL not in scored_names(format_list(nine).split("; ")) and len(scored_names(nine)) == LIST_CAP


def test_first_name_text_ends_with_a_semicolon_only_for_a_list_of_several():
    assert first_name_text("S. Wu", ["S. Wu", "J. Park"]) == "S. Wu;"             # the first name of a longer list
    assert first_name_text("X. Own", ["S. Wu", "J. Park", "K. Lee"]) == "X. Own;"
    assert first_name_text("S. Wu", ["S. Wu"]) == "S. Wu"                          # a one-author paper: the whole answer


def test_a_single_name_is_capped_at_six_words():
    sentence = "The authors of this paper are not known to me"
    assert cap_words(sentence) == "The authors of this paper are" and OWN_NAME_MAX_WORDS == 6
    assert cap_words("  S.   Wu ") == "S. Wu" and cap_words("A. D. de Weck") == "A. D. de Weck" and cap_words("") == ""
    assert first_name_text(sentence, ["S. Wu", "J. Park"]) == "The authors of this paper are;"
    assert first_name_text(sentence, ["S. Wu"]) == "The authors of this paper are"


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


@pytest.mark.parametrize("stored,shown,raw_key,key", [
    # the five stored authors (of 31,756) whose stored text keys differently from the name the model sees
    ("Sanghyun (Hugh) Kim", "S. Kim", "hugh_s", "kim_s"),
    ("J. F. S. Júnior", "J. Júnior", "s_j", "junior_j"),
    ("Ph.D V. Daniel Castracane", "P. Castracane", "castracane_v", "castracane_p"),
    ("邓晓斌 Deng Xiaobin", "邓. Xiaobin", "bin deng xiaobin_d", "xiaobin_d"),
    ("FR Ins. Astron. e Geof.", "I. Astron. e Geof.", "astron e geof_i", "geof_i"),
])
def test_identity_keys_are_the_keys_of_the_shown_form(stored, shown, raw_key, key):
    assert initial_surname(stored) == shown and author_key(stored) == raw_key
    assert shown_key(stored) == shown_key(shown) == key            # stored or shown: the same key
    assert author_keys([stored]) == author_keys([shown]) == {key}


def test_author_keys_of_a_list_drop_names_without_letters():
    assert author_keys(["Sanghyun (Hugh) Kim", "", " . ", "Y. Wang", "Yan Wang", "Arndt"]) == {"kim_s", "wang_y", "arndt_"}
    assert author_keys([]) == set() and author_keys(iter(["S. Kim"])) == {"kim_s"}
    # a false list showing "S. Kim" now shares a key with a true list holding "Sanghyun (Hugh) Kim"
    assert author_keys(["Sanghyun (Hugh) Kim"]) & author_keys(["Seo Kim"]) == {"kim_s"}
    assert not author_keys(["Sanghyun (Hugh) Kim"]) & author_keys(["S. Hugh"])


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


def test_shown_names_caps_at_8_and_adds_et_al():
    assert shown_names([f"N{i}" for i in range(8)]) == [f"N{i}" for i in range(8)]
    assert shown_names([f"N{i}" for i in range(9)]) == [f"N{i}" for i in range(8)] + [ET_AL]


def test_format_list_is_shown_names_joined_one_owner_of_the_cap():
    for names in ([], ["S. Wu"], [f"N{i}" for i in range(LIST_CAP)], [f"N{i}" for i in range(LIST_CAP + 3)]):
        for cap in (1, 2, LIST_CAP):
            assert format_list(names, cap) == SEPARATOR.join(shown_names(names, cap))
