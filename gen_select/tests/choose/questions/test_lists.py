"""questions/lists.py: the prompt's exact text for a 3-option paper; the options (all: every list in list_id order,
or the top k of a rule); the parse (the first integer in 1..n, out of range kept apart, none: null); the pick (more
than half of the orders, else no majority; one list is its own pick, none no pick); the options settings refused."""

import pytest

from gen_select.choose.numbered import question_text
from gen_select.choose.questions import QUESTIONS, lists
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

LINE = {"lists": [{"list_id": 0, "shown_text": "a"}, {"list_id": 1, "shown_text": "b"},
                  {"list_id": 2, "shown_text": "c"}],
        "ranks": {"count_then_names": [2, 0, 1]}}


def test_the_prompt_for_three_lists_exactly():
    text = question_text(lists.PROMPT_FILE, "A title", 1999, ["Gary T. Horowitz; Veronika E. Hubeny", "X. Y",
                                                               "Z. W; Q. R"])
    assert text == EXPECTED
    assert "Exactly one" not in text and "four" not in text and "letter" not in text


def test_the_options_all_in_list_id_order_or_the_top_k_of_a_rule():
    assert QUESTIONS["lists"] is lists
    assert lists.options_of(LINE, "all", None) == [{"id": 0, "text": "a"}, {"id": 1, "text": "b"},
                                                   {"id": 2, "text": "c"}]
    assert [o["id"] for o in lists.options_of(LINE, 2, "count_then_names")] == [2, 0]
    assert lists.n_candidates(LINE) == 3


@pytest.mark.parametrize("text, n, want", [
    ("12", 30, ([12], [])), ("0, 31, 4", 30, ([4], [0, 31])), ("List 12 is correct", 30, ([12], [])),
    ("3, 3", 5, ([3], [])), ("2, 3", 5, ([2], [])),                      # one number only: the first
    ("I cannot tell", 30, (None, [])), ("", 30, (None, [])), (None, 30, (None, [])), ("45", 30, (None, [45])),
    ("none", 30, (None, [])),                                             # no "none" for lists: unparsed
])
def test_the_parse(text, n, want):
    assert lists.parse(text, n) == want


def test_the_pick():
    assert lists.pick([5, 9, 2], [5]) == (5, "majority")
    assert lists.pick([5, 9, 2], []) == (None, "no_majority")
    assert lists.unasked([4]) == (4, "only_option") and lists.unasked([]) == (None, "no_options")


@pytest.mark.parametrize("options, rule", [("all", "count_then_names"), (1, "count_then_names"), (4, None),
                                           (4, "no_such_rule"), ("every", None), (True, "count_then_names")])
def test_options_settings_that_do_not_fit_are_refused(options, rule):
    with pytest.raises(ConfigError):
        lists.check_options(options, rule, "x.yaml")
    lists.check_options("all", None, "x.yaml")
    lists.check_options(4, "count_then_names", "x.yaml")
