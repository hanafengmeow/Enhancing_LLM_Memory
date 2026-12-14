"""numbered_replies.py: a reply to the numbered names question is "none", a list of numbers or other text; a number out
of range stands for nothing, a number written twice counts once, a number list cut at the token limit loses its last
number unless it ends in a separator; the counts of a run."""

import pytest

from analysis.score.rows.numbered_replies import COUNTS, NONE, NUMBERS, OTHER, NumberedReply, read_numbers, reply_counts


def test_the_docstring_s_worked_examples():
    """30 options. The numbers are the answer in the order written; ";" separates too; a leading "Answer:" and one
    trailing separator are no part of the list."""
    assert read_numbers("3, 17, 5", "stop", 30) == NumberedReply(NUMBERS, (3, 17, 5))
    assert read_numbers("Answer: 3; 17;", "stop", 30) == NumberedReply(NUMBERS, (3, 17), answer_prefix=True)
    assert read_numbers("3, 31, 3, 5", "stop", 30) == NumberedReply(NUMBERS, (3, 5), out_of_range=1, repeated=1)
    assert read_numbers("4, 1", "length", 30) == NumberedReply(NUMBERS, (4,), last_dropped=True, cut=True)
    assert read_numbers("4, 1,", "length", 30) == NumberedReply(NUMBERS, (4, 1), cut=True)
    for text in ("none", "None.", "Answer: none", ' "none" '):
        assert read_numbers(text, "stop", 30).form == NONE and read_numbers(text, "stop", 30).numbers == ()
    for text in ("Kaiming He, Jian Sun", "34: none", "3 and 5", "", None, "   ", "3, 5.", "3 5", "1, none", "1,, 2", ", 1", "1: Ann Lee"):
        assert read_numbers(text, "stop", 30) == NumberedReply(OTHER), text


@pytest.mark.parametrize("text, numbers", [("7", (7,)), (" 7 ", (7,)), ("7,", (7,)), ("1,2;3", (1, 2, 3)), ("1 ,\n2", (1, 2)),
                                           ("03, 3", (3,)), ("0, 1", (1,)), ("12345678901234567890", ())])
def test_a_list_of_numbers_in_other_spellings(text, numbers):
    assert read_numbers(text, "stop", 9).numbers == numbers and read_numbers(text, "stop", 9).form == NUMBERS


def test_only_ascii_digits_are_numbers():
    assert read_numbers("\N{ARABIC-INDIC DIGIT THREE}, \N{ARABIC-INDIC DIGIT FIVE}", "stop", 9).form == OTHER               # Arabic-Indic digits: not what the question numbers with


def test_the_cut_rule():
    """A number list cut at the token limit may end in an unfinished number ("4, 1" of "4, 12"): the last number is
    dropped before anything else is told, so it is neither chosen nor counted as out of range or repeated. A list
    that ends in a separator was cut between two numbers and keeps all. A reply that stopped by itself keeps all."""
    assert read_numbers("4, 99", "length", 30) == NumberedReply(NUMBERS, (4,), last_dropped=True, cut=True)
    assert read_numbers("4, 4", "length", 30) == NumberedReply(NUMBERS, (4,), last_dropped=True, cut=True)
    assert read_numbers("12", "length", 30) == NumberedReply(NUMBERS, (), last_dropped=True, cut=True)    # nothing is left
    assert read_numbers("4, 1; ", "length", 30) == NumberedReply(NUMBERS, (4, 1), cut=True)
    assert read_numbers("4, 1", "stop", 30) == NumberedReply(NUMBERS, (4, 1))
    assert read_numbers("none", "length", 30) == NumberedReply(NONE, cut=True)
    assert read_numbers("Ann Lee; Bo Pa", "length", 30) == NumberedReply(OTHER, cut=True)                 # scored as written, cut


def test_the_counts_of_a_run():
    replies = [read_numbers(t, f, 5) for t, f in (("none", "stop"), ("Answer: 1, 2", "stop"), ("1, 9, 9", "stop"), ("2, 2", "stop"),
                                                 ("3, 4", "length"), ("3, 4,", "length"), ("Ann Lee", "stop"), ("", "stop"))]
    assert reply_counts(replies) == {"replies": 8, "none": 1, "number_lists": 5, "other_text": 2, "answer_prefix": 1, "out_of_range": 1,
                                     "repeated": 1, "cut": 2, "cut_last_number_dropped": 1}
    assert reply_counts([]) == dict.fromkeys(COUNTS, 0) and list(reply_counts(replies)) == list(COUNTS)
