"""answer_run.py: the texts a run answers (all of them, a smoke run spread over every (source, relation) group, a
shard's share), and the end of a run that does not hold its expected rows."""

import pytest

from popqa.common.answer_run import run_texts, smoke_texts
from popqa.common.questions import load_questions


def test_a_full_run_answers_every_distinct_text(inputs):
    assert len(run_texts(None, None)) == 18_647


def test_a_smoke_run_holds_every_source_and_relation_group(inputs):
    questions = load_questions(inputs / "data" / "inputs")
    group = {q["qid"]: (q["source"], q["relation"]) for q in questions}
    all_groups = {group[t["text_id"]] for t in run_texts(None, None)}
    smoke = run_texts(200, None)
    assert len(smoke) == 200 and {group[t["text_id"]] for t in smoke} == all_groups
    assert len(all_groups) == 85              # PopQA 16, its rewritten part 14, EntityQA 23, WITQA 32
    order = [t["text_id"] for t in run_texts(None, None)]
    assert [order.index(t["text_id"]) for t in smoke] == sorted(order.index(t["text_id"]) for t in smoke)
    assert run_texts(200, None) == smoke                                  # no randomness


def test_smoke_texts_take_the_groups_in_turn():
    texts = [{"text_id": i} for i in "abcdefg"]
    group = {"a": "x", "b": "x", "c": "x", "d": "y", "e": "z", "f": "z", "g": "x"}
    assert [t["text_id"] for t in smoke_texts(texts, group, 3)] == ["a", "d", "e"]
    assert [t["text_id"] for t in smoke_texts(texts, group, 5)] == ["a", "b", "d", "e", "f"]
    assert [t["text_id"] for t in smoke_texts(texts, group, 99)] == list("abcdefg")


def test_shards_split_the_texts_without_overlap(inputs):
    full = [t["text_id"] for t in run_texts(None, None)]
    parts = [[t["text_id"] for t in run_texts(None, (k, 3))] for k in (1, 2, 3)]
    assert sorted(sum(parts, [])) == sorted(full) and parts[0] == full[0::3]


def test_a_limit_below_one_is_refused(inputs):
    with pytest.raises(Exception, match="limit"):
        run_texts(0, None)
