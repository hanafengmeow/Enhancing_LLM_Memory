"""options.py: the options of one text on the design's example and the edge cases (no answer, ties, separators)."""

from popqa.merge.options import options_of, shown


def verdict(labels, answers):
    return {"text_id": "popqa:1", "n_candidates": len(labels), "labels": labels, "answers": answers, "how": ["rule"] * len(labels)}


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
