"""recognition/selection.py: the pure selection rules (design 7.1, 7.2). threshold: every id with score >= tau, ties at
tau taken whole, tau None selects nobody, with vote counts an id with 0 votes is never selected (B requires a vote even
at tau 0). tie_digest: sha256 hex of the UTF-8 compact JSON [seed, text_id, normal] with literal Unicode. top1: the
largest score; exact ties go to the smallest tie_digest, the same rule when every score is 0 (a guess, reported)."""

import hashlib
import json
import math

import pytest

from shared_core.recognition.selection import threshold, tie_digest, top1

SEED = 42


def _digest(seed, text_id, normal):
    return hashlib.sha256(json.dumps([seed, text_id, normal], ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


# --- threshold ---------------------------------------------------------------------------------------------------

def test_threshold_takes_ties_at_tau_whole_in_id_order():
    scores = {3: 0.5, 1: 0.75, 2: 0.5, 4: 0.25}
    assert threshold(scores, 0.5, None) == [1, 2, 3]
    assert threshold(scores, 0.75, None) == [1]
    assert threshold(scores, 0.8, None) == []


def test_threshold_none_selects_nobody():
    assert threshold({1: 1.0, 2: 0.0}, None, None) == []
    assert threshold({1: 1.0}, None, {1: 8}) == []


def test_threshold_zero_votes_never_selected():
    """B at tau 0: every score passes, but a spelling nobody voted for is not selected."""
    scores = {1: 0.0, 2: 0.125, 3: 0.0}
    votes = {1: 0, 2: 1, 3: 0}
    assert threshold(scores, 0.0, votes) == [2]
    assert threshold(scores, -1.0, votes) == [2]
    assert threshold(scores, 0.0, None) == [1, 2, 3]           # A: no vote rule, a score of 0 passes tau 0


def test_threshold_negative_scores_and_empty_pool():
    """A's scores are log-odds, often negative."""
    assert threshold({1: -2.5, 2: -0.25, 3: 1.5}, -0.25, None) == [2, 3]
    assert threshold({}, 0.5, None) == []
    assert threshold({}, 0.5, {}) == []


def test_threshold_refuses_missing_vote_counts_and_non_finite_values():
    with pytest.raises(ValueError):
        threshold({1: 0.5, 2: 0.5}, 0.5, {1: 1})                # id 2 has no vote count
    with pytest.raises(ValueError):
        threshold({1: math.nan}, 0.5, None)
    with pytest.raises(ValueError):
        threshold({1: 0.5}, math.nan, None)
    with pytest.raises(ValueError):
        threshold({1: math.inf}, 0.5, None)


# --- tie_digest --------------------------------------------------------------------------------------------------

def test_tie_digest_exact_bytes_with_a_non_ascii_normal():
    payload = b'[42,"t17","S\xc3\xa3o Paulo"]'                  # literal UTF-8, no separator whitespace
    assert tie_digest(SEED, "t17", "São Paulo") == hashlib.sha256(payload).hexdigest()
    assert tie_digest(SEED, "t17", "São Paulo") == _digest(SEED, "t17", "São Paulo")
    escaped = hashlib.sha256(b'[42,"t17","S\\u00e3o Paulo"]').hexdigest()
    assert tie_digest(SEED, "t17", "São Paulo") != escaped


def test_tie_digest_ascii_and_quotes():
    assert tie_digest(7, "t1", "Paris") == hashlib.sha256(b'[7,"t1","Paris"]').hexdigest()
    assert tie_digest(7, "t1", 'He said "hi"') == hashlib.sha256(b'[7,"t1","He said \\"hi\\""]').hexdigest()
    assert len(tie_digest(7, "t1", "Paris")) == 64


# --- top1 --------------------------------------------------------------------------------------------------------

def test_top1_takes_the_largest_score():
    got = top1({0: 0.25, 1: 0.875, 2: 0.5}, {0: "Lyon", 1: "Paris", 2: "Nice"}, SEED, "t1")
    assert got == {"pick": 1, "top_score": 0.875, "n_tied": 1, "tie_broken": False}


def test_top1_breaks_an_exact_tie_by_the_smallest_digest():
    normals = {0: "Paris", 1: "Lyon", 2: "Nice"}
    got = top1({0: 0.5, 1: 0.5, 2: 0.125}, normals, SEED, "t9")
    want = min((0, 1), key=lambda i: _digest(SEED, "t9", normals[i]))
    assert got == {"pick": want, "top_score": 0.5, "n_tied": 2, "tie_broken": True}


def test_top1_tie_ignores_order_and_ids():
    """Neither option order nor id breaks a tie: the same normals under other ids pick the same normal."""
    normals = {0: "Paris", 1: "Lyon", 2: "Nice"}
    a = top1({0: 0.5, 1: 0.5, 2: 0.5}, normals, SEED, "t3")
    b = top1({2: 0.5, 1: 0.5, 0: 0.5}, {2: "Nice", 1: "Lyon", 0: "Paris"}, SEED, "t3")
    c = top1({10: 0.5, 11: 0.5, 12: 0.5}, {10: "Nice", 11: "Paris", 12: "Lyon"}, SEED, "t3")
    assert normals[a["pick"]] == normals[b["pick"]] == {10: "Nice", 11: "Paris", 12: "Lyon"}[c["pick"]]


def test_top1_all_zero_is_a_reported_guess_by_the_same_rule():
    normals = {0: "Paris", 1: "Lyon", 2: "None"}                 # a literal "None" answer is an ordinary option
    got = top1({0: 0.0, 1: 0.0, 2: 0.0}, normals, SEED, "t5")
    want = min(normals, key=lambda i: _digest(SEED, "t5", normals[i]))
    assert got == {"pick": want, "top_score": 0.0, "n_tied": 3, "tie_broken": True}


def test_top1_single_option_and_empty_pool():
    assert top1({4: 0.0}, {4: "Paris"}, SEED, "t1") == {"pick": 4, "top_score": 0.0, "n_tied": 1, "tie_broken": False}
    assert top1({}, {}, SEED, "t1") == {"pick": None, "top_score": None, "n_tied": 0, "tie_broken": False}


def test_top1_seed_and_text_id_enter_the_tie_break():
    """The digest depends on seed and text id; over many keys the tie of two normals is not always won by one."""
    normals = {0: "Paris", 1: "Lyon"}
    picks = {top1({0: 1.0, 1: 1.0}, normals, s, f"t{i}")["pick"] for s in (1, 2, 3) for i in range(10)}
    assert picks == {0, 1}


def test_top1_refuses_missing_normals_equal_tied_normals_and_non_finite_scores():
    with pytest.raises(ValueError):
        top1({0: 0.5, 1: 0.25}, {0: "Paris"}, SEED, "t1")
    with pytest.raises(ValueError):
        top1({0: 0.5, 1: 0.5}, {0: "Paris", 1: "Paris"}, SEED, "t1")   # equal digests: no rule decides
    with pytest.raises(ValueError):
        top1({0: math.nan, 1: 0.5}, {0: "Paris", 1: "Lyon"}, SEED, "t1")
