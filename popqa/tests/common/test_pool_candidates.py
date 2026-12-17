"""pool_candidates.py: the questions are PopQA's own file only (14,267 qids, 13,068 distinct texts, keyed by text id), a
text's merge row becomes its pool (one candidate per merge option, its id the option number, its place the option's
place), a text without a merge row is refused, and an explicit empty options list is an empty pool (design 2.4, 8)."""

import pytest

from shared_core.common.runs import UpstreamError
from shared_core.recognition.schema import Candidate, Question

from popqa.common.pool_candidates import pool_rows, popqa_texts, to_questions

from ..recognize.conftest import merge_row


def test_the_questions_are_popqa_s_own_file_keyed_by_text_id(inputs):
    texts = popqa_texts(None)
    qids = [q for t in texts for q in t["qids"]]
    assert len(texts) == 13_068 and len(qids) == 14_267 == len(set(qids))
    assert all(q.startswith("popqa:") for q in qids)
    assert all(t["text_id"] == t["qids"][0] for t in texts)
    assert all(set(t) == {"text_id", "question", "relation", "qids"} for t in texts)      # no gold answer reaches a GPU step


def test_a_question_text_asked_by_another_file_too_keeps_only_its_popqa_qids(inputs):
    """'Who is the author of World of Wonder?' is popqa:6213518 and entityqa:1246 in the four files; this step answers
    PopQA's file only, so its text holds the PopQA qid alone."""
    t = next(t for t in popqa_texts(None) if t["text_id"] == "popqa:6213518")
    assert t["qids"] == ["popqa:6213518"]


def test_a_limit_takes_that_many_texts_the_same_every_time(inputs):
    five = popqa_texts(5)
    assert len(five) == 5 and five == popqa_texts(5)
    assert len({t["relation"] for t in five}) == 5                     # taken in turn from every relation


def test_a_shard_takes_every_nth_text(inputs):
    texts = popqa_texts(5)
    assert popqa_texts(5, (1, 2)) == texts[0::2] and popqa_texts(5, (2, 2)) == texts[1::2]


def test_each_text_gets_its_merge_row_as_its_pool_with_its_qids(inputs):
    texts = popqa_texts(3)
    rows = {t["text_id"]: merge_row(t["text_id"], o) for t, o in zip(texts, (["Paris", "None"], [], ["Banjul"]))}
    rows["entityqa:1"] = merge_row("entityqa:1", ["extra"])           # a LongTailQA text of the merge run: not read
    pools = pool_rows(texts, rows)
    assert [p["text_id"] for p in pools] == [t["text_id"] for t in texts]
    assert [p["qids"] for p in pools] == [t["qids"] for t in texts]
    assert [p["question"] for p in pools] == [t["question"] for t in texts]
    assert pools[0]["options"] == [{"option": 0, "text": "Paris", "normal": "paris"},
                                   {"option": 1, "text": "None", "normal": "none"}]
    assert pools[1]["options"] == []                                   # an explicit empty row: an empty pool


def test_a_text_without_a_merge_row_is_refused(inputs):
    texts = popqa_texts(None)
    rows = {t["text_id"]: merge_row(t["text_id"], ["x"]) for t in texts}
    gone = texts[100]["text_id"]
    del rows[gone]
    with pytest.raises(UpstreamError, match=gone):
        pool_rows(texts, rows)


def test_every_popqa_text_bound_when_the_merge_run_holds_them_all(inputs):
    texts = popqa_texts(None)
    pools = pool_rows(texts, {t["text_id"]: merge_row(t["text_id"], ["x", "y"]) for t in texts})
    assert len(pools) == 13_068 and sum(len(p["qids"]) for p in pools) == 14_267


def test_options_not_numbered_0_1_in_order_are_refused(inputs):
    """A candidate's id is its option number and its place the option's place; merge numbers them 0, 1, ...: anything
    else is not a merge row as merge writes it."""
    t = popqa_texts(1)[0]
    with pytest.raises(UpstreamError):
        pool_rows([t], {t["text_id"]: merge_row(t["text_id"], ["a", "b"], numbers=[1, 0])})


def test_pools_become_question_records(inputs):
    texts = popqa_texts(2)
    pools = pool_rows(texts, {texts[0]["text_id"]: merge_row(texts[0]["text_id"], ["Ann Lee", "A. Lee"]),
                              texts[1]["text_id"]: merge_row(texts[1]["text_id"], [])})
    qs = to_questions(pools)
    tid = texts[0]["text_id"]
    assert qs[0] == Question(tid, {"question": texts[0]["question"]},
                             (Candidate(tid, 0, "Ann Lee", 0), Candidate(tid, 1, "A. Lee", 1)))
    assert qs[1].candidates == () and qs[1].question_id == texts[1]["text_id"]
