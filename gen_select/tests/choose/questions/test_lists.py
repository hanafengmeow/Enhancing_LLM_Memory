"""questions/lists.py: the prompt's exact text for a 3-option paper; the options (all: every list in list_id order,
or the top k of a rule, before the pipeline's shuffle); the options settings refused; nothing that reads an answer."""

import pytest

from shared_core.authorship.questions.numbered import question_text
from gen_select.choose.questions import PROMPTS_DIR, QUESTIONS, lists
from shared_core.common.config import ConfigError

EXPECTED = """You are an academic assistant. Your task is to choose one author list, the one most likely to be correct, \
for an academic paper. You will be given a paper title, its publication year, and several candidate author lists, each \
labelled with a number.

- Respond with a single number: the label of the list you choose.
- Do not add any explanation, notes, or extra content.

Here are some examples:

Question: Which of the following is the author list of the paper titled 'Why men are at higher risk for \
hepatocellular carcinoma?' which was published in 2012?
1: V. Keng, D. Largaespada, A. Villanueva
2: M. Sherman, J. Bruix, A. Forner
3: J. Llovet, S. Ricci, V. Mazzaferro
4: H. El-Serag, K. Rudolph, A. Marrero
Answer: 1

Question: Which of the following is the author list of the paper titled 'Research as an influence on teaching' which \
was published in 1984?
1: J. Centra
2: K. R. Jolls
3: P. Ramsden
4: M. Prosser
Answer: 2

Now, answer the following question:
Question: Which of the following is the author list of the paper titled 'A title' which was published in 1999?
1: Gary T. Horowitz; Veronika E. Hubeny
2: X. Y
3: Z. W; Q. R
Answer:
"""

LINE = {"lists": [{"list_id": 0, "shown_text": "Ann Adams; Bob Brown", "people": [0, 1]},
                  {"list_id": 1, "shown_text": "Cy Chen", "people": [2]},
                  {"list_id": 2, "shown_text": "Di Diaz; Ann Adams", "people": [0, 3]}],
        "ranks": {"count_then_names": [2, 0, 1]}}


def test_the_prompt_for_three_lists_exactly():
    text = question_text(PROMPTS_DIR / "mc_choose_lists.txt", "A title", 1999, ["Gary T. Horowitz; Veronika E. Hubeny", "X. Y",
                                                               "Z. W; Q. R"])
    assert text == EXPECTED
    assert "Exactly one" not in text and "four" not in text and "letter" not in text


def test_the_options_all_in_list_id_order_or_the_top_k_of_a_rule():
    assert QUESTIONS["lists"] is lists
    assert lists.options_of(LINE, "all", None) == [{"id": 0, "text": "Ann Adams, Bob Brown"},
                                                   {"id": 1, "text": "Cy Chen"},
                                                   {"id": 2, "text": "Di Diaz, Ann Adams"}]
    assert [o["id"] for o in lists.options_of(LINE, 2, "count_then_names")] == [2, 0]
    assert lists.MIN_ASKED == 2


@pytest.mark.parametrize("options, rule", [("all", "count_then_names"), (1, "count_then_names"), (4, None),
                                           (4, "no_such_rule"), ("every", None), (True, "count_then_names")])
def test_options_settings_that_do_not_fit_are_refused(options, rule):
    with pytest.raises(ConfigError):
        lists.check_options(options, rule, "x.yaml")
    lists.check_options("all", None, "x.yaml")
    lists.check_options(4, "count_then_names", "x.yaml")


def test_a_list_option_is_its_names_on_one_line_joined_by_commas():
    # the user's rule (2026-11-01): one option, one complete list on one line, "name, name"; the words around the
    # names and the model's line breaks are not shown; a name's own spaces are made single
    lst = {"list_id": 0, "people": [0, 1],
           "shown_text": "The authors of the paper, published in 1969, are:\n\nJosé Luis  Reynoso; Carlos\nSáinz."}
    assert lists.list_text(lst) == "José Luis Reynoso, Carlos Sáinz"     # the closing full stop removed
    assert "\n" not in lists.list_text(lst)


def test_a_list_of_cut_answers_is_split_where_step_2_joined_it():
    # Step 2 shows a list whose answers were all cut as their names joined by SHOWN_JOIN; when splitting that text as
    # an answer does not give the list's people, it is split at SHOWN_JOIN (the way it was built)
    from gen_select.group.results import SHOWN_JOIN
    sentence = "I could not find the author names for the paper titled X"
    lst = {"list_id": 4, "people": [0], "shown_text": SHOWN_JOIN.join([sentence])}
    assert lists.list_names(lst) == [sentence]


def test_a_list_whose_names_do_not_match_its_people_is_refused():
    with pytest.raises(ValueError, match="list 7"):
        lists.list_names({"list_id": 7, "people": [0, 1, 2], "shown_text": "Ann Adams; Bob Brown"})


def test_the_v2_prompt_says_the_range_and_its_examples_answer_neither_1_nor_2():
    """mc_choose_lists_v2.txt (user, 2026-11-25, after the first try answered "1" 34% and "2" 9% of 1,365 times): the
    same two examples, the true list moved to 3 and 4; "{n}" filled with the number of options shown."""
    text = question_text(PROMPTS_DIR / "mc_choose_lists_v2.txt", "A title", 1999, ["Gary T. Horowitz; V. Hubeny",
                                                                               "X. Y", "Z. W; Q. R"])
    assert "3 candidate author lists, numbered 1 to 3" in text and "a single number from 1 to 3:" in text
    assert "position of a list says nothing" in text and "{" not in text
    assert [s.splitlines()[0] for s in text.split("Answer: ")[1:3]] == ["3", "4"]
    assert "3: V. Keng, D. Largaespada, A. Villanueva" in text and "4: K. R. Jolls" in text
    assert text.endswith("1: Gary T. Horowitz; V. Hubeny\n2: X. Y\n3: Z. W; Q. R\nAnswer:\n")
    assert lists.PROMPTS == ("mc_choose_lists.txt", "mc_choose_lists_v2.txt")
