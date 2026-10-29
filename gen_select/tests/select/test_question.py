"""question.py: each option once at each letter; the prompt is the prior work's without the count and without
"Exactly one is correct", with the user's task sentence and the options as written; a generated letter is read only
among the question's letters."""

from gen_select.select.question import orders, parse_letter, question_text


def test_every_option_stands_once_at_every_letter():
    assert orders(3) == [[0, 1, 2], [1, 2, 0], [2, 0, 1]]
    for m in (2, 4, 8):
        assert all(sorted(order[i] for order in orders(m)) == list(range(m)) for i in range(m))


def test_the_prompt_as_decided():
    text = question_text("A title", 1999, ["Gary T. Horowitz; Veronika E. Hubeny", "X. Y"])
    assert "Your task is to choose one author list, the one most likely to be correct, for an academic paper." in text
    assert "Exactly one is correct" not in text and "four candidate" not in text and "A, B, C, or D" not in text
    assert text.endswith("published in 1999?\nA: Gary T. Horowitz; Veronika E. Hubeny\nB: X. Y\nAnswer:\n")
    assert "A: V. Keng, D. Largaespada, A. Villanueva" in text                      # the prior work's example kept


def test_a_letter_is_read_only_among_the_questions_letters():
    assert parse_letter(" B", "ABC") == "B" and parse_letter("The answer is C.", "ABC") == "C"
    assert parse_letter("H", "ABCD") is None and parse_letter("", "AB") is None and parse_letter("H", "ABCDEFGH") == "H"
