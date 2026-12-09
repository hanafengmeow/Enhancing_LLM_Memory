"""The names question (choose/names.py; the user, 2026-12-09): the user's prompt byte for byte, the names on one line
separated by "; ", names that would misread on the line refused, and, on the tiny model, the row of each question:
the answer as written, stored raw with the order shown; no read-out, nothing parsed."""

import pytest

from shared_core.llm.batching import token_ids

from starts_choice.choose import names as question, questions

PAPERS = {"a": {"title": "Student Team Learning", "year": 1984}, "b": {"title": "Attention Is All You Need", "year": 2017}}

NAMES_PROMPT = "mc_write_names.txt"
# The user's prompt of 2026-12-09, as given in the brief, byte for byte ({title}, {year}, {names} the placeholders).
USERS_NAMES_PROMPT = """You are an academic assistant. Your task is to write the authors of an academic paper. You will be given a paper title, its publication year, and candidate names separated by semicolons (;). The names are in random order: the position of a name says nothing about whether it is correct.

- Write only the names you are sure are authors of the paper, as they are written in the list, separated by semicolons (;).
- If you are sure of none of them, write "none".
- Do not add any explanation, notes, or extra content.

Here are some examples:

Question: Who are the authors of the paper titled 'Why men are at higher risk for hepatocellular carcinoma?' which was published in 2012?
Candidate names: M. Sherman; J. Llovet; V. Keng; H. El-Serag; J. Bruix; S. Ricci; D. Largaespada; K. Rudolph; A. Forner; A. Villanueva; V. Mazzaferro; A. Marrero
Answer: V. Keng; D. Largaespada; A. Villanueva

Question: Who are the authors of the paper titled 'Research as an influence on teaching' which was published in 1984?
Candidate names: J. Centra; P. Ramsden; K. R. Jolls; M. Prosser
Answer: K. R. Jolls

Now, answer the following question:
Question: Who are the authors of the paper titled '{title}' which was published in {year}?
Candidate names: {names}
Answer:
"""


def test_the_names_prompt_is_the_user_s_byte_for_byte():
    assert questions.prompt_file(NAMES_PROMPT).read_text(encoding="utf-8") == USERS_NAMES_PROMPT
    assert questions.prompt_file(NAMES_PROMPT).read_bytes() == USERS_NAMES_PROMPT.encode("utf-8")


def test_the_names_question_shows_the_names_on_one_line_separated_by_semicolons():
    """The names in the order shown, joined by "; ", after "Candidate names: "; the title and year as the prompt says.
    Example: "Karen L. Schmitz" and "Kathryn H. Schmitz" (one person to the core's matcher) are both on the line."""
    names = ["Karen L. Schmitz", "Tetsuo Imai", "Kathryn H. Schmitz", "Toshio Imai"]
    text = question.names_text(questions.prompt_file(NAMES_PROMPT), "Student Team Learning", 1984, names)
    want_tail = ("Now, answer the following question:\nQuestion: Who are the authors of the paper titled 'Student Team "
                 "Learning' which was published in 1984?\nCandidate names: Karen L. Schmitz; Tetsuo Imai; Kathryn H. "
                 "Schmitz; Toshio Imai\nAnswer:\n")
    assert text == USERS_NAMES_PROMPT.replace("{title}", "Student Team Learning").replace("{year}", "1984").replace(
        "{names}", "Karen L. Schmitz; Tetsuo Imai; Kathryn H. Schmitz; Toshio Imai")
    assert text.endswith(want_tail) and "1: " not in text
    one = question.names_text(questions.prompt_file(NAMES_PROMPT), "T {x}", "1999", ["Ann Lee"])   # braces in a title stay
    assert one.endswith("titled 'T {x}' which was published in 1999?\nCandidate names: Ann Lee\nAnswer:\n")


NAME_ITEMS = [{"paper_id": "a", "order": 0, "shift": 0, "shown": [1, 2, 3], "texts": ["Ann Lee", "Bo Park", "Cy Diaz"]},
              {"paper_id": "b", "order": 0, "shift": 0, "shown": [2, 1], "texts": ["Ivy Chen", "Jo Kim"]},
              {"paper_id": "a", "order": 1, "shift": 1, "shown": [2, 3, 1], "texts": ["Bo Park", "Cy Diaz", "Ann Lee"]}]


@pytest.fixture(scope="module")
def named(tokenizer, tiny_model):
    return question.ask_names(tiny_model, tokenizer, questions.prompt_file(NAMES_PROMPT), PAPERS, NAME_ITEMS,
                               max_new_tokens=4, batch_size=2)


def test_the_names_question_s_answer_is_stored_raw_with_the_order_shown(tokenizer, tiny_model, named):
    """One row an item, in the items' order: the options in the order shown, the answer as written (greedy) with its
    token ids, finish reason and each token's log p; no read-out of any position and nothing parsed."""
    from starts_choice.choose.readout import written_answers
    from starts_choice.choose.results import NAMES_QUESTION_COLUMNS
    assert len(named) == 3
    for it, row in zip(NAME_ITEMS, named):
        assert list(row) == list(NAMES_QUESTION_COLUMNS) and "first" not in row and "second" not in row
        assert [row[k] for k in ("paper_id", "order", "shift", "shown")] == [it[k] for k in ("paper_id", "order", "shift", "shown")]
        p = PAPERS[it["paper_id"]]
        ids = token_ids(tokenizer, question.names_prompt(tokenizer, questions.prompt_file(NAMES_PROMPT), p["title"], p["year"], it["texts"]))
        assert row["prompt_tokens"] == len(ids) and row["n_options"] == len(it["shown"])
        (answer, read, logps, end) = written_answers(tiny_model, tokenizer, [ids], 4, 1, None)[0]
        assert read is None and (row["generated_text"], row["token_ids"], row["finish_reason"]) == (answer.text, answer.token_ids, answer.finish_reason)
        assert row["token_logps"] == pytest.approx(logps, abs=1e-4) and len(row["token_logps"]) == row["n_tokens"] <= 4
        assert (row["end_logp"] is None) == (row["finish_reason"] == "length")
        assert row["generated_text"] == tokenizer.decode(row["token_ids"], skip_special_tokens=True)
    assert not {"chosen", "names", "picked", "parsed"} & set(named[0])
    assert question.ask_names(tiny_model, tokenizer, questions.prompt_file(NAMES_PROMPT), PAPERS, [], 4, 2) == []


def test_the_names_question_shows_the_line_in_the_order_of_each_question(tokenizer, named):
    """The two orders of paper a show the same names in another order: another prompt (the line), so the model is
    asked twice. The rendered prompt is the chat template around the line."""
    a0 = question.names_prompt(tokenizer, questions.prompt_file(NAMES_PROMPT), "Student Team Learning", 1984, NAME_ITEMS[0]["texts"])
    a1 = question.names_prompt(tokenizer, questions.prompt_file(NAMES_PROMPT), "Student Team Learning", 1984, NAME_ITEMS[2]["texts"])
    assert "Candidate names: Ann Lee; Bo Park; Cy Diaz\nAnswer:" in a0 and "Candidate names: Bo Park; Cy Diaz; Ann Lee\nAnswer:" in a1
    assert a0.startswith("<|im_start|>user\n") and a0 != a1


def test_the_names_prompt_v2_is_the_user_s_text_and_its_examples_are_not_dataset_papers():
    """Prompt v2 (the user, 2026-12-09): the task stated as choosing from the list, most candidates are no authors, the
    surest name first, long example lists with short answers and a "none" example. v1's first example ("Why men are at
    higher risk for hepatocellular carcinoma?") is a tune paper of split v3; no example title of v2 is a paper of the
    input files."""
    import json
    from starts_choice.choose.questions import prompt_file
    text = prompt_file("mc_write_names_v2.txt").read_text(encoding="utf-8")
    assert text.startswith("You are an academic assistant. Your task is to choose, from a list of candidate names, the names "
                           "that are authors of an academic paper, and write them out.")
    for piece in ("Most of the candidate names are not authors of the paper.", "the name you are most sure of first.",
                  "Answer: Kaiming He; Xiangyu Zhang; Shaoqing Ren; Jian Sun", "Answer: K. R. Jolls", "Answer: none",
                  "Candidate names: {names}\nAnswer:"):
        assert piece in text, piece
    titles = {json.loads(l)["title"].lower().strip(" .?") for f in ("build", "tune", "test")
              for l in (prompt_file("mc_write_names_v2.txt").parents[2] / "data" / "inputs" / f"papers_{f}_v3.jsonl")
              .read_text(encoding="utf-8").split("\n") if l}
    examples = ["deep residual learning for image recognition", "research as an influence on teaching", "attention is all you need"]
    assert not [t for t in examples if t in titles]
    assert "why men are at higher risk for hepatocellular carcinoma" in titles         # v1's first example: a dataset paper
