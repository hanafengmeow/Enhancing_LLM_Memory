"""recognition/schema.py: the record types and the shared names. A Question's candidates belong to it, sit at places
0, 1, ... in pool order and have distinct ids; an empty tuple is a confirmed empty pool; "Ann Lee" and "A. Lee" are two
candidates. Only valid and partial windows vote."""

import pytest

from shared_core.recognition.schema import (METHOD_NAMES, REPLY_FORMATS, VOTING_STATUSES, WINDOW_STATUSES, Candidate,
                                            Question)


def test_the_docstring_example():
    q = Question("p1", {"title": "T", "year": 2001},
                 (Candidate("p1", 1, "Ann Lee", 0), Candidate("p1", 2, "A. Lee", 1)))
    assert [c.text for c in q.candidates] == ["Ann Lee", "A. Lee"] and q.fields["year"] == 2001


def test_an_empty_pool_is_a_question_without_candidates():
    assert Question("p0", {"title": "T", "year": 2001}).candidates == ()


def test_records_are_frozen_and_compare_by_value():
    c = Candidate("p1", 1, "Ann Lee", 0)
    with pytest.raises(AttributeError):
        c.text = "A. Lee"
    assert c == Candidate("p1", 1, "Ann Lee", 0) and hash(c) == hash(Candidate("p1", 1, "Ann Lee", 0))
    a, b = Question("p1", {"title": "T"}), Question("p1", {"title": "U"})
    assert a != b and hash(a) == hash(b)                          # fields compared, not hashed (a dict)


@pytest.mark.parametrize("cands", [
    (Candidate("p2", 1, "Ann Lee", 0),),                                         # another question's candidate
    (Candidate("p1", 1, "Ann Lee", 1),),                                         # places not from 0
    (Candidate("p1", 1, "Ann Lee", 0), Candidate("p1", 2, "A. Lee", 0)),         # a place twice
    (Candidate("p1", 2, "A. Lee", 1), Candidate("p1", 1, "Ann Lee", 0)),         # not in pool order
    (Candidate("p1", 1, "Ann Lee", 0), Candidate("p1", 1, "A. Lee", 1)),         # an id twice
])
def test_inconsistent_candidates_are_refused(cands):
    with pytest.raises(ValueError):
        Question("p1", {}, cands)


def test_merge_option_ids_may_start_at_zero():
    """PopQA's merge options are numbered from 0, people options from 1: ids are only required to be distinct."""
    q = Question("t1", {"question": "Q?"}, (Candidate("t1", 0, "Paris", 0), Candidate("t1", 1, "None", 1)))
    assert [c.candidate_id for c in q.candidates] == [0, 1]


def test_the_shared_names():
    assert METHOD_NAMES == ("binary", "comparative")
    assert REPLY_FORMATS == ("multi", "single")
    assert set(VOTING_STATUSES) == {"valid", "partial"} and set(VOTING_STATUSES) <= set(WINDOW_STATUSES)
    assert len(set(WINDOW_STATUSES)) == len(WINDOW_STATUSES) == 7
    assert {"abstain", "empty", "truncated", "mixed", "invalid"} == set(WINDOW_STATUSES) - set(VOTING_STATUSES)
