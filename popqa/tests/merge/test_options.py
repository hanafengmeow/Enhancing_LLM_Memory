"""options.py: the options of one text on the design's example and the edge cases (no answer, ties, separators)."""

import pytest

from popqa.merge.options import options_of, shown


def verdict(labels, answers):
    """A judge row; ``answers`` given as one answer (or None) per candidate, stored as lists as the judge writes them."""
    return {"text_id": "popqa:1", "n_candidates": len(labels), "labels": labels,
            "answers": [a if isinstance(a, list) else ([] if a is None else [a]) for a in answers],
            "how": ["rule"] * len(labels)}


def test_the_design_example():
    row = options_of(verdict(["answer", "answer", "answer", "unsure", "no_answer"], ["Paris", "paris", "Lyon", None, None]))
    assert [(o["text"], o["candidates"]) for o in row["options"]] == [("Paris", [0, 1]), ("Lyon", [2])]
    assert row["n_unsure"] == 1 and row["options"][0]["spellings"] == [["Paris", 1], ["paris", 1]]


def test_the_spelling_most_candidates_wrote_is_shown_and_ties_go_to_the_first():
    row = options_of(verdict(["answer"] * 4, ["the Beatles", "The Beatles", "The Beatles", "Beatles"]))
    assert len(row["options"]) == 1 and row["options"][0]["text"] == "The Beatles"
    row = options_of(verdict(["answer"] * 2, ["USA", "U.S.A."]))
    assert row["options"][0]["text"] == "USA" and row["options"][0]["candidates"] == [0, 1]


def test_options_ordered_by_count_then_first_candidate():
    row = options_of(verdict(["answer"] * 5, ["Lyon", "Paris", "Paris", "Nice", "Lyon"]))
    assert [o["text"] for o in row["options"]] == ["Lyon", "Paris", "Nice"]
    assert [o["option"] for o in row["options"]] == [0, 1, 2]


def test_no_answer_gives_no_option():
    row = options_of(verdict(["no_answer", "unsure"], [None, None]))
    assert row["options"] == [] and row["n_unsure"] == 1


def test_a_semicolon_in_an_answer_never_splits_the_list():
    assert shown("Rock;  Roll") == "Rock, Roll" and shown("a; b\n c") == "a, b c"


def test_answers_in_another_script_are_left_out_and_counted():
    row = options_of(verdict(["answer"] * 4, ["racing game", "\u8d5b\u8f66\u6e38\u620f", "Hawai\u02bbi", "\u041c\u043e\u0441\u043a\u0432\u0430"]))
    assert [o["text"] for o in row["options"]] == ["racing game", "Hawai\u02bbi"] and row["n_non_english"] == 2


def test_a_candidate_with_several_answers_gives_each_of_them():
    row = options_of(verdict(["answer", "answer"], [["politician", "lawyer"], "lawyer"]))
    assert [(o["text"], o["candidates"]) for o in row["options"]] == [("lawyer", [0, 1]), ("politician", [0])]


def test_only_the_first_candidates_enter():
    """The design's example with first = 2: only candidates 0 and 1 enter, the one option "Paris"."""
    v = verdict(["answer", "answer", "answer", "unsure", "no_answer"], ["Paris", "paris", "Lyon", None, None])
    row = options_of(v, 2)
    assert [(o["text"], o["candidates"]) for o in row["options"]] == [("Paris", [0, 1])]
    assert row["n_candidates"] == 2 and row["n_unsure"] == 0
    assert options_of(v, 5) == options_of(v) and options_of(v, 4)["n_unsure"] == 1


def test_first_above_the_candidates_is_refused():
    with pytest.raises(ValueError, match="first_candidates 6 above its 5"):
        options_of(verdict(["answer"] * 5, ["a", "b", "c", "d", "e"]), 6)
