"""method.py: which option a written choice names, on each kind of reply."""

import pytest

from popqa.common.normal import normal_form
from popqa.evaluate.method import (ABSTAIN, CONTAINED, EXACT, NO_OPTIONS, OTHER, SEVERAL, SINGLE, method_answers,
                                   named_option)


def opts(*texts):
    return [{"option": i, "text": t, "normal": normal_form(t)} for i, t in enumerate(texts)]


@pytest.mark.parametrize("written,how,option", [
    ("Paris", EXACT, 0), ("paris.", EXACT, 0), ("The answer is Lyon.", CONTAINED, 1), ("none", ABSTAIN, None),
    ("I don't know.", ABSTAIN, None), ("Paris or Lyon", SEVERAL, None), ("Marseille", OTHER, None),
    ("Washington", OTHER, None),
])
def test_named_option(written, how, option):
    o = opts("Paris", "Lyon", "Washington, D.C.")
    got_how, got = named_option(written, o)
    assert got_how == how and (got["option"] if got else None) == option


def test_nested_options_are_read_exactly_first():
    """"Washington" and "Washington, D.C." are both options: an exact match decides, not containment."""
    o = opts("Washington", "Washington, D.C.")
    assert named_option("Washington, D.C.", o)[1]["option"] == 1 and named_option("Washington", o)[1]["option"] == 0


def test_one_answer_per_order_and_texts_not_asked():
    o = opts("Paris", "Lyon")
    got = method_answers(o, [{"order": 1, "text": "Lyon", "shown": [0, 1]}, {"order": 0, "text": "Paris", "shown": [1, 0]}])
    assert [(a["order"], a["how"], a["option"]["option"], a["position"]) for a in got] == [(0, EXACT, 0, 1), (1, EXACT, 1, 1)]
    assert method_answers(opts("Paris"), [])[0]["how"] == SINGLE and method_answers([], [])[0]["how"] == NO_OPTIONS


@pytest.mark.parametrize("written,how,option", [
    ("Answer: Paris", EXACT, 0), ("answer:  Lyon", EXACT, 1), ("Answer: none", ABSTAIN, None),
    ("Answer: Veliko Tarnovo", EXACT, 3), ("He was born in Veliko Tarnovo.", SEVERAL, None),
    ("Rodgers; Hart", SEVERAL, None), ("Answer: Marseille", OTHER, None), ("Paris, not Lyon", SEVERAL, None),
])
def test_the_echoed_label_and_an_option_inside_another(written, how, option):
    """The smoke run of 2026-12-09: 281 of 804 replies began with the prompt's last word "Answer:" ("Answer: none" read
    as other, "Answer: Veliko Tarnovo" as several since it holds the option "Tarnovo" too). A text holding two options
    stays several even when one holds the other (code review of ba142b50: "Georgia, not Georgia Tech")."""
    o = opts("Paris", "Lyon", "Tarnovo", "Veliko Tarnovo", "Rodgers", "Hart")
    got_how, got = named_option(written, o)
    assert got_how == how and (got["option"] if got else None) == option


def test_an_option_that_itself_begins_with_answer_is_still_read():
    o = opts("Answer Records", "Lyon")
    assert named_option("Answer Records", o)[1]["option"] == 0


def test_a_select_prediction_is_one_answer_naming_its_option():
    """A select run (popqa/select) gives one pick per question: the option of its own pool, read by number and checked
    against the text the select run stored (a select run over another pool is refused, never re-matched by text). Its
    kind follows the method: A and the frequency control score every option (scored); B's pick is voted, or a
    zero-vote guess."""
    from popqa.evaluate.method import EMPTY_POOL, GUESSED, SCORED, VOTED, select_answers
    o = opts("Paris", "Lyon")
    pred = lambda method, guessed=False: {"method": method, "option": 1, "text": "Lyon", "guessed": guessed,
                                          "empty_pool": False}
    got = select_answers(pred("binary"), o)
    assert [(a["order"], a["how"], a["written"], a["option"]["option"], a["position"], a["n_shown"]) for a in got] == \
           [(None, SCORED, "Lyon", 1, None, 2)]
    assert select_answers(pred("frequency"), o)[0]["how"] == SCORED
    assert select_answers(pred("comparative"), o)[0]["how"] == VOTED
    assert select_answers(pred("comparative", guessed=True), o)[0]["how"] == GUESSED
    empty = select_answers({"method": "binary", "option": None, "text": None, "guessed": False, "empty_pool": True}, [])
    assert [(a["how"], a["written"], a["option"]) for a in empty] == [(EMPTY_POOL, None, None)]
    with pytest.raises(ValueError):
        select_answers({**pred("binary"), "text": "Nice"}, o)                                   # another pool's text
    with pytest.raises(ValueError):
        select_answers({"method": "binary", "option": None, "text": None, "guessed": False, "empty_pool": True}, o)
    with pytest.raises(ValueError):
        select_answers(pred("binary", guessed=True), o)                                       # A never guesses
