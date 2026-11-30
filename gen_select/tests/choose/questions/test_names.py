"""questions/names.py: the prompt's exact text for a 3-name paper (its examples: the correct names neither first nor
consecutive); the options (every person once, in person order, by first spelling, before the pipeline's shuffle; or
the top k of a people's rule, in the rule's order); an options setting that is neither refused; nothing that reads an
answer."""

import pytest

from shared_core.authorship.questions.numbered import question_text
from gen_select.choose.questions import PROMPTS_DIR, QUESTIONS, names
from shared_core.common.config import ConfigError

EXPECTED = """You are an academic assistant. Your task is to choose every name that is an author of an academic paper. \
You will be given a paper title, its publication year, and several candidate names, each labelled with a number.

- Respond with the numbers of the names you choose, separated by commas, or "none" if none of them is an author of \
the paper.
- Do not add any explanation, notes, or extra content.

Here are some examples:

Question: Which of the following names are authors of the paper titled 'Why men are at higher risk for \
hepatocellular carcinoma?' which was published in 2012?
1: M. Sherman
2: J. Llovet
3: V. Keng
4: H. El-Serag
5: J. Bruix
6: S. Ricci
7: D. Largaespada
8: K. Rudolph
9: A. Forner
10: A. Villanueva
11: V. Mazzaferro
12: A. Marrero
Answer: 3, 7, 10

Question: Which of the following names are authors of the paper titled 'Research as an influence on teaching' which \
was published in 1984?
1: J. Centra
2: P. Ramsden
3: K. R. Jolls
4: M. Prosser
Answer: 3

Now, answer the following question:
Question: Which of the following names are authors of the paper titled 'A title' which was published in 1999?
1: Gary T. Horowitz
2: V. Hubeny
3: X. Y
Answer:
"""

LINE = {"people": [{"person": 1, "name": "B. Two", "spellings": {}}, {"person": 0, "name": "A. One", "spellings": {}}]}


def test_the_prompt_for_three_names_exactly():
    assert question_text(PROMPTS_DIR / "mc_choose_names.txt", "A title", 1999, ["Gary T. Horowitz", "V. Hubeny", "X. Y"]) == EXPECTED


def test_the_examples_teach_neither_the_first_numbers_nor_a_run():
    text = (PROMPTS_DIR / "mc_choose_names.txt").read_text(encoding="utf-8")
    assert "Exactly one" not in text and "list you choose" not in text
    first = text.split("Answer: ")[1].splitlines()[0]
    assert first == "3, 7, 10"                                     # V. Keng, D. Largaespada, A. Villanueva
    assert "3: V. Keng" in text and "7: D. Largaespada" in text and "10: A. Villanueva" in text


def test_the_options_every_person_in_person_order():
    assert QUESTIONS["names"] is names
    assert names.options_of(LINE, "all", None) == [{"id": 0, "text": "A. One"}, {"id": 1, "text": "B. Two"}]
    assert names.MIN_ASKED == 1


@pytest.mark.parametrize("options, rule", [(4, None), (4, "count_then_names"), ("all", "count_then_names"),
                                           ("all", "answer_count"), (0, "answer_count"), (True, "answer_count"),
                                           ("30", "answer_count"), (2.0, "answer_count")])
def test_an_options_setting_that_is_neither_all_nor_a_top_k_of_a_peoples_rule_is_refused(options, rule):
    with pytest.raises(ConfigError):
        names.check_options(options, rule, "x.yaml")
    names.check_options("all", None, "x.yaml")
    names.check_options(30, "answer_count", "x.yaml")
    names.check_options(1, "total_probability", "x.yaml")


def test_the_top_k_people_of_a_rule_in_the_rules_order_and_fewer_people_than_k_are_all_shown():
    line = {"people": [{"person": i, "name": n} for i, n in enumerate(["A. One", "B. Two", "C. Three"])],
            "people_ranks": {"answer_count": [2, 0, 1], "total_probability": [1, 2, 0]}}
    assert names.options_of(line, 2, "answer_count") == [{"id": 2, "text": "C. Three"}, {"id": 0, "text": "A. One"}]
    assert [o["id"] for o in names.options_of(line, 2, "total_probability")] == [1, 2]
    assert [o["id"] for o in names.options_of(line, 50, "answer_count")] == [2, 0, 1]
    assert names.RANKED == "people_rankings"


def test_a_name_option_has_no_line_break_and_no_extra_space():
    line = {"people": [{"person": 0, "name": "Sharon L. Tan  \nChen", "spellings": {"Sharon L. Tan  \nChen": [0]}}]}
    assert names.options_of(line, "all", None) == [{"id": 0, "text": "Sharon L. Tan Chen"}]


def test_a_name_option_loses_its_final_full_stop_but_not_its_initials():
    line = {"people": [{"person": i, "name": n, "spellings": {n: [0]}}
                       for i, n in enumerate(["M. A. Khan.", "B. Two", "S. N. ..", "..."])]}
    assert [o["text"] for o in names.options_of(line, "all", None)] == ["M. A. Khan", "B. Two", "S. N", "..."]
