"""answers.py: how one answer is read into names and scored. Each decided rule (the user, 2026-12-14) with a worked
example: a name once; levels L1-L4 match, L5 does not; a cut answer loses its last name; a leading "Answer:"; "none";
precision without names has no value."""

import pytest

from analysis.score.answers import METRICS, NO_VALUE, Answer, read_names, score_answer

GOLD = ["Kaiming He", "Xiangyu Zhang", "Shaoqing Ren", "Jian Sun"]


def test_a_name_written_more_than_once_counts_once():
    assert read_names("Kaiming He; Wei Liu; Kaiming He; Wei  Liu.; K. He", "stop") == ["Kaiming He", "Wei Liu", "K. He"]
    twice, once = score_answer(GOLD, "Kaiming He; Wei Liu; Wei Liu; Wei Liu", "stop"), score_answer(GOLD, "Kaiming He; Wei Liu", "stop")
    assert twice == once and (once["m"], once["h"], once["u"], once["names"]) == (1, 1, 3, 2)


def test_levels_1_to_4_are_a_true_author_and_the_surname_alone_is_made_up():
    """L1 the exact name, L4 surname + first initial ("K. He"); L5, the surname alone ("He"), is a made-up name and its
    author is missed. Strict M needs L1-L3."""
    exact, initial, surname = (score_answer(GOLD, t, "stop") for t in ("Kaiming He", "K. He", "He"))
    assert (exact["m"], exact["m_strict"], exact["h"], exact["u"]) == (1, 1, 0, 3)
    assert (initial["m"], initial["m_strict"], initial["h"], initial["u"]) == (1, 0, 0, 3)
    assert (surname["m"], surname["m_strict"], surname["h"], surname["u"]) == (0, 0, 1, 4)


def test_an_answer_cut_at_the_token_limit_loses_its_last_name():
    """The panel's cut rule on a ';'-separated list: the last name may be half written ("Jian S") and is not scored;
    a list that ends in the separator was cut between two names and keeps them all; a stopped answer keeps its last
    name."""
    assert read_names("Kaiming He; Wei Liu; Jian S", "length") == ["Kaiming He", "Wei Liu"]
    assert read_names("Kaiming He; Wei Liu; Jian Sun;", "length") == ["Kaiming He", "Wei Liu", "Jian Sun"]
    assert read_names("Kaiming He; Wei Liu; Jian Sun", "stop") == ["Kaiming He", "Wei Liu", "Jian Sun"]
    assert read_names("Kaiming He", "length") == [] and score_answer(GOLD, "Kaiming He", "length")["no_names"] == 1
    cut, whole = score_answer(GOLD, "Kaiming He; Jian Sun", "length"), score_answer(GOLD, "Kaiming He; Jian Sun", "stop")
    assert (cut["m"], whole["m"]) == (1, 2)


def test_a_leading_answer_is_removed():
    assert read_names("Answer: Kaiming He; Jian Sun", "stop") == ["Kaiming He", "Jian Sun"]
    assert score_answer(GOLD, "Answer: Kaiming He; Jian Sun", "stop") == score_answer(GOLD, "Kaiming He; Jian Sun", "stop")


@pytest.mark.parametrize("text", ["none", "None", "Answer: none", "none.", "", "   ", None])
def test_none_is_an_answer_with_no_names(text):
    """Not a made-up name called "none" (what the panel alone would count: H 1): M 0, H 0, U every true author."""
    got = score_answer(GOLD, text, "stop")
    assert read_names(text, "stop") == [] and (got["m"], got["h"], got["u"], got["names"], got["no_names"]) == (0, 0, 4, 0, 1)
    assert got["precision"] is NO_VALUE and (got["coverage"], got["recall"], got["f1"], got["perfect"], got["any"]) == (0, 0, 0, 0, 0)


def test_an_item_none_in_a_list_is_no_name():
    assert read_names("Kaiming He; Wei Liu; none", "stop") == ["Kaiming He", "Wei Liu"]
    assert score_answer(GOLD, "Kaiming He; none", "stop")["h"] == 0


def test_the_metrics_of_the_worked_example():
    """4 true authors; 1 of them named, 2 made-up names."""
    got = score_answer(GOLD, "Wei Liu; Xiangyu Zhang; Li Wang", "stop")
    assert list(got) == list(METRICS)
    assert (got["m"], got["h"], got["u"], got["names"], got["m_strict"]) == (1, 2, 3, 3, 1)
    assert got["coverage"] == 1 / 4 and got["recall"] == 1 / 6 and got["precision"] == 1 / 3 and got["f1"] == 2 / 7
    assert (got["perfect"], got["any"], got["first_author"], got["no_names"]) == (0, 1, 0, 0)
    full = score_answer(GOLD, "; ".join(reversed(GOLD)), "stop")
    assert (full["perfect"], full["first_author"], full["coverage"], full["recall"], full["precision"], full["f1"]) == (1, 1, 1, 1, 1, 1)
    extra = score_answer(GOLD, "; ".join([*GOLD, "Wei Liu"]), "stop")                    # every true author and one made-up name
    assert (extra["perfect"], extra["coverage"], extra["precision"]) == (0, 1, 4 / 5)
    assert score_answer(GOLD, "K. He; Wei Liu", "stop")["first_author"] == 1             # the first author, anywhere, at any level L1-L4
    with pytest.raises(ValueError, match="no true author"):
        score_answer([], "Kaiming He", "stop")


def test_an_answer_carries_what_a_reader_said_about_it():
    assert Answer("Ann Lee") == ("Ann Lee", "stop", False, False, False)
    assert Answer("", "stop", read=True, rule_agrees=True).rule_agrees
