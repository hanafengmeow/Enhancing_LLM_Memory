"""questions/names.py: the prompt's exact text for a 3-name paper (its examples: the correct names neither first nor
consecutive); the options (every person in person order, by first spelling); the parse (every integer in 1..n,
deduplicated; "none" as the first word: the empty set; neither: null); the pick (every person over half, maybe none);
any options setting but all refused."""

import pytest

from gen_select.choose.numbered import question_text
from gen_select.choose.questions import QUESTIONS, names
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
    assert question_text(names.PROMPT_FILE, "A title", 1999, ["Gary T. Horowitz", "V. Hubeny", "X. Y"]) == EXPECTED


def test_the_examples_teach_neither_the_first_numbers_nor_a_run():
    text = names.PROMPT_FILE.read_text(encoding="utf-8")
    assert "Exactly one" not in text and "list you choose" not in text
    first = text.split("Answer: ")[1].splitlines()[0]
    assert first == "3, 7, 10"                                     # V. Keng, D. Largaespada, A. Villanueva
    assert "3: V. Keng" in text and "7: D. Largaespada" in text and "10: A. Villanueva" in text


def test_the_options_every_person_in_person_order():
    assert QUESTIONS["names"] is names
    assert names.options_of(LINE, "all", None) == [{"id": 0, "text": "A. One"}, {"id": 1, "text": "B. Two"}]
    assert names.n_candidates(LINE) == 2


@pytest.mark.parametrize("text, n, want", [
    ("2, 4", 5, ([2, 4], [])), ("3, 3", 5, ([3], [])), ("4, 9, 1", 5, ([4, 1], [9])),
    ("None", 5, ([], [])), ("none.", 5, ([], [])), ("NONE of them", 5, ([], [])), ("None. 3", 5, ([], [])),
    ("Nonetheless 2", 5, ([2], [])),                                     # "none" only as a word of its own
    ("", 5, (None, [])), (None, 5, (None, [])), ("Smith", 5, (None, [])), ("9", 5, (None, [9])),
])
def test_the_parse(text, n, want):
    assert names.parse(text, n) == want


def test_the_pick_may_be_empty_and_a_paper_without_people_has_none():
    assert names.pick([1, 2, 4], [4]) == ([4], "majority") and names.pick([1, 2], []) == ([], "majority")
    assert names.unasked([]) == (None, "no_options")
    with pytest.raises(ValueError):
        names.unasked([3])


@pytest.mark.parametrize("options, rule", [(4, None), (4, "count_then_names"), ("all", "count_then_names")])
def test_any_options_setting_but_all_is_refused(options, rule):
    with pytest.raises(ConfigError):
        names.check_options(options, rule, "x.yaml")
    names.check_options("all", None, "x.yaml")
