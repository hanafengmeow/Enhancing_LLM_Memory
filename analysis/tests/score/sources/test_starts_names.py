"""sources/starts_names.py: the reply as written is the answer; a reply with extra text takes the paragraph its
reader's label names; a reply in the readers' scope without a label refuses the run; the last-paragraph rule is only
counted against the labels."""

import pytest
from shared_core.common.config import ConfigError
from shared_core.common.runs import UpstreamError
from starts_runs import IDS, label

from analysis.score.answers import Answer
from analysis.score.sources import starts_names

from ..conftest import CUT_IN_EXPLANATION, LABELS, NAMES_SOURCE, REPLIES, SECOND_THOUGHT, THEN_NONE

SPEC = {k: v for k, v in NAMES_SOURCE.items() if k != "kind"}


def test_the_section_s_keys_and_values():
    assert starts_names.KEYS == ("folder", "inputs", "choose_tag", "shards", "read_shards", "labels_tag")
    starts_names.check_section(SPEC, "x.yaml")
    for change in ({"labels_tag": " "}, {"labels_tag": None}, {"folder": "analysis"}):
        with pytest.raises(ConfigError):
            starts_names.check_section({**SPEC, **change}, "x.yaml")


def test_a_labelled_reply_gives_the_paragraph_its_label_names():
    """Worked examples. A list, an explanation, a shorter list: the reader says paragraph 3. A list, then "none": the
    reader says none. A list, then an explanation cut at the token limit: the reader says paragraph 1, which ended by
    itself, so nothing is dropped from it; the last-paragraph rule would have taken the cut explanation."""
    got = starts_names.labelled_answer(SECOND_THOUGHT, "stop", label("p1", 1, SECOND_THOUGHT, 3))
    assert got == Answer("Ann Lee", "stop", read=True, rule_agrees=True, cut_before_final=False)
    assert starts_names.labelled_answer(SECOND_THOUGHT, "stop", label("p1", 1, SECOND_THOUGHT, 1)) == Answer(
        "Ann Lee; Bo Park; Zed Nobody", "stop", read=True, rule_agrees=False)                    # the reader kept the first list
    assert starts_names.labelled_answer(THEN_NONE, "stop", label("p2", 0, THEN_NONE, "none")) == Answer("", "stop", True, True, False)
    cut = starts_names.labelled_answer(CUT_IN_EXPLANATION, "length", label("p5", 0, CUT_IN_EXPLANATION, 1, True, "length"))
    assert cut == Answer("Ivy Chen; Jo Kim", "stop", read=True, rule_agrees=False, cut_before_final=True)
    last = starts_names.labelled_answer("Ann Lee\n\nIvy Chen; Jo Ki", "length", label("p5", 0, "Ann Lee\n\nIvy Chen; Jo Ki", 2, False, "length"))
    assert last == Answer("Ivy Chen; Jo Ki", "length", read=True, rule_agrees=True)              # the cut last paragraph stays cut


def test_every_order_has_its_answer(asked_names):
    people, choose, labels = asked_names(answer_runs=["answer/a1"])
    got = starts_names.load(SPEC, "qwen3-32b")
    assert got["answers"]["p1"] == [Answer("Ann Lee; Bo Park; Zed Nobody"), Answer("Ann Lee", "stop", True, True, False)]
    assert got["answers"]["p2"] == [Answer("", "stop", True, True, False), Answer("Eve Stone")]
    assert got["answers"]["p3"] == [Answer("Answer: Flo Ward; Gus Hill"), Answer("none")]          # read as written; scored later
    assert got["answers"]["p5"] == [Answer("Ivy Chen; Jo Kim", "stop", True, False, True), Answer("Ivy Chen; Jo Ki", "length")]
    assert got["answers"]["p4"] == [Answer("")] and got["orders"]["p4"] == 0 and got["orders"]["p5"] == 2   # p4 was not asked
    assert got["read_ids"] == IDS and got["answer_runs"] == ["answer/a1"]
    assert got["readers"] == {"labels_run": labels, "read": 3, "rule_agrees": 2, "cut_before_final": 1, "none": 1, "labels_unused": 0}
    assert got["settings"]["options_run"] == people and got["settings"]["labels_run"] == labels
    assert got["upstream_runs"] == [*choose, people, labels]


def test_a_reply_in_scope_without_a_label_refuses_the_run(asked_names):
    """No silent fallback to a rule: two of the three replies with extra text are not labelled."""
    asked_names(labels=LABELS[:1])
    with pytest.raises(UpstreamError, match="2 reply\\(ies\\) in the readers' scope have no label in final_answer/.*_t "
                                            "\\(the first: paper p2, order 0\\).*nothing falls back to a rule"):
        starts_names.load(SPEC, "qwen3-32b")


def test_no_labels_run_and_labels_of_other_replies_are_refused(asked_names, starts):
    asked_names(labels=None)
    with pytest.raises(UpstreamError, match="0 complete runs tagged t under final_answer/ of model qwen3-32b"):
        starts_names.load(SPEC, "qwen3-32b")
    edited = [label("p1", 1, SECOND_THOUGHT + " ", 3), *LABELS[1:]]                             # a label given for another text
    starts.labels("u", edited)
    with pytest.raises(UpstreamError, match="1 label\\(s\\) of final_answer/.*_u were given for another text .*paper p1, order 1"):
        starts_names.load({**SPEC, "labels_tag": "u"}, "qwen3-32b")
    starts.labels("v", LABELS, choose_tag="another")
    with pytest.raises(UpstreamError, match="labels other replies than the ones read here.*\\['choose_tag'\\]"):
        starts_names.load({**SPEC, "labels_tag": "v"}, "qwen3-32b")
    starts.labels("w", LABELS, scope_rule="an older scope")
    with pytest.raises(UpstreamError, match="by another scope: \\['scope_rule'\\]"):
        starts_names.load({**SPEC, "labels_tag": "w"}, "qwen3-32b")


def test_labels_of_replies_that_are_not_read_are_counted_not_used(asked_names, starts):
    """Shards 1 and 3 only (p1, p3, p4, p6): the labels of p2 and p5 are of replies that are not read here."""
    asked_names()
    got = starts_names.load({**SPEC, "read_shards": [1, 3]}, "qwen3-32b")
    assert sorted(got["answers"]) == ["p1", "p3", "p4", "p6"] and got["readers"]["read"] == 1 and got["readers"]["labels_unused"] == 2


def test_a_people_run_of_other_input_files_is_refused(starts):
    people = starts.people("o", starts.lists("l", {}), sha=["e" * 64])
    starts.choose("n", 3, REPLIES, "people", people)
    starts.labels("t", LABELS)
    with pytest.raises(UpstreamError, match="its input files have the sha256 \\['eeeeeeee'\\]"):
        starts_names.load(SPEC, "qwen3-32b")
    starts.choose("x", 3, REPLIES, "lists", people)
    with pytest.raises(UpstreamError, match="ask about a lists run, a people run's options are read here"):
        starts_names.load({**SPEC, "choose_tag": "x"}, "qwen3-32b")
