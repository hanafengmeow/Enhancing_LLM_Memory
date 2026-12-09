"""question.py: the approved prompt word for word, the options on one line, and the orders (min(n, 4), every option
once per order, the same orders every time)."""

import pytest

from popqa.choose.question import PROMPT_FILE, orders, question_prompt, question_text

OPTIONS = [{"option": i, "text": t} for i, t in enumerate(["Paris", "Lyon", "Nice", "Lille", "Metz"])]


def test_the_question_word_for_word():
    text = question_text("What is the capital of France?", ["Lyon", "Paris"])
    assert text.startswith("You are a knowledgeable assistant. Your task is to answer a question by choosing from "
                           "candidate answers.")
    assert '- If you are sure of none of them, write "none".' in text
    assert text.endswith("Now, answer the following question:\nQuestion: What is the capital of France?\n"
                         "Candidate answers: Lyon; Paris\nAnswer:")
    assert "Candidate answers: Nathaniel Hawthorne; Herman Melville; Mark Twain\nAnswer: Herman Melville" in text


def test_braces_are_sent_as_written_and_a_separator_in_an_option_is_refused():
    assert "Question: Who wrote {x}?" in question_text("Who wrote {x}?", ["{a}", "b"])
    with pytest.raises(ValueError, match="separator"):
        question_text("Q?", ["a; b", "c"])


def test_one_user_message_in_the_chat_template(tokenizer):
    p = question_prompt(tokenizer, "Q?", ["a", "b"])
    assert p.startswith("<|im_start|>user\n") and p.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert "<|im_start|>system" not in p


@pytest.mark.parametrize("n,want", [(2, 2), (3, 3), (4, 4), (5, 4), (32, 4)])
def test_min_n_4_orders_each_a_permutation_the_same_every_time(n, want):
    opts = [{"option": i, "text": f"o{i}"} for i in range(n)]
    got = orders(opts, 42, "popqa:1", 4)
    assert len(got) == want and all(sorted(o["shown"]) == list(range(n)) for o in got)
    assert all(o["texts"] == [f"o{i}" for i in o["shown"]] for o in got)
    assert orders(opts, 42, "popqa:1", 4) == got


def test_with_32_options_every_option_stands_once_in_each_quarter():
    opts = [{"option": i, "text": f"o{i}"} for i in range(32)]
    got = orders(opts, 42, "popqa:1", 4)
    for opt in range(32):
        assert sorted(o["shown"].index(opt) // 8 for o in got) == [0, 1, 2, 3]


def test_another_text_gets_another_base_order():
    opts = [{"option": i, "text": f"o{i}"} for i in range(8)]
    assert orders(opts, 42, "popqa:1", 4)[0]["shown"] != orders(opts, 42, "popqa:2", 4)[0]["shown"]


def test_the_prompt_file_has_no_trailing_newline():
    assert PROMPT_FILE.read_text(encoding="utf-8").endswith("Answer:")


def test_the_whole_question_byte_for_byte_with_the_options_in_the_order_given():
    """The approved prompt (2026-12-09) as one string, for one question; the options stay in the order given (an order
    is shown as it is, never sorted)."""
    text = question_text("What is the capital of Tattnall County?", ["Savannah", "Reidsville", "Glennville"])
    assert text == (
        "You are a knowledgeable assistant. Your task is to answer a question by choosing from candidate answers. "
        "You will be given a question and candidate answers separated by semicolons (;). The candidates are in random "
        "order: the position of a candidate says nothing about whether it is correct.\n\n"
        "- Write the one candidate you are sure is the correct answer, as it is written in the list.\n"
        '- If you are sure of none of them, write "none".\n'
        "- Do not add any explanation, notes, or extra content.\n\n"
        "Here are some examples:\n\n"
        "Question: Who wrote the novel Moby-Dick?\n"
        "Candidate answers: Nathaniel Hawthorne; Herman Melville; Mark Twain\n"
        "Answer: Herman Melville\n\n"
        "Question: What is the largest ocean on Earth?\n"
        "Candidate answers: Atlantic Ocean; Indian Ocean; Pacific Ocean; Arctic Ocean\n"
        "Answer: Pacific Ocean\n\n"
        "Now, answer the following question:\n"
        "Question: What is the capital of Tattnall County?\n"
        "Candidate answers: Savannah; Reidsville; Glennville\n"
        "Answer:")
