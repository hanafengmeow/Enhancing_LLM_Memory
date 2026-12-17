"""policy.py: one text's pick by top1 (design 7.2): the largest score; exact ties broken by the smallest sha256 of
[seed, text_id, normal] (selection.tie_digest), never by option order or frequency; scheme A's score is L_yes - L_no,
scheme B's votes / m with invalid and abstaining windows in the denominator; a pool tied at zero votes (B) still gets
the reproducible pick, marked guessed, with its kind of zero-vote case (all valid abstentions, abstentions beside failed
replies, no valid reply at all); an empty pool gives an empty prediction."""

import pytest

from shared_core.recognition.selection import tie_digest

from popqa.common.normal import normal_form
from popqa.select.policy import ABSTAIN_AND_FAILED, ALL_ABSTAIN, ALL_FAILED, pick

SEED = 42


def pool(*texts, tid="popqa:1"):
    return {"text_id": tid, "qids": [tid], "question": "Q?",
            "options": [{"option": i, "text": t, "normal": normal_form(t)} for i, t in enumerate(texts)]}


def a_rows(p, *scores):
    return [{"question_id": p["text_id"], "candidate_id": i, "score": s} for i, s in enumerate(scores)]


def b_rows(p, *windows):
    """``(members, status, picked)`` per window."""
    return [{"question_id": p["text_id"], "window": w, "members": list(m), "status": st, "picked": list(pk)}
            for w, (m, st, pk) in enumerate(windows)]


def test_binary_takes_the_largest_score():
    p = pool("Paris", "Lyon", "Nice")
    got = pick("binary", p, a_rows(p, -1.0, 2.5, 0.3), SEED, 8)
    assert (got["option"], got["text"], got["normal"], got["top_score"]) == (1, "Lyon", "lyon", 2.5)
    assert (got["n_tied"], got["tie_broken"], got["guessed"], got["empty_pool"], got["zero_vote"]) == (1, False, False, False, None)
    assert got["n_options"] == 3


def test_an_exact_tie_goes_to_the_smallest_digest_of_seed_text_id_normal_not_to_option_order():
    for tid in ("popqa:1", "popqa:2", "popqa:3", "popqa:4"):
        p = pool("Paris", "Lyon", "Nice", tid=tid)
        got = pick("binary", p, a_rows(p, 1.5, 1.5, -3.0), SEED, 8)
        want = min((0, 1), key=lambda i: tie_digest(SEED, tid, p["options"][i]["normal"]))
        assert got["option"] == want and got["n_tied"] == 2 and got["tie_broken"] is True and got["guessed"] is False
    p = pool("Paris", "Lyon", tid="popqa:9")
    d = {i: tie_digest(SEED, "popqa:9", o["normal"]) for i, o in enumerate(p["options"])}
    reversed_pool = pool("Lyon", "Paris", tid="popqa:9")
    first = pick("binary", p, a_rows(p, 0.0, 0.0), SEED, 8)
    second = pick("binary", reversed_pool, a_rows(reversed_pool, 0.0, 0.0), SEED, 8)
    assert first["text"] == second["text"] == p["options"][min(d, key=d.get)]["text"]     # order plays no part


def test_comparative_scores_votes_over_m_appearances_abstentions_kept_in_the_denominator():
    """Two options, two windows: window 0 shows (Paris, Lyon) and picks Lyon; window 1 shows (Lyon, Paris) and
    abstains. Lyon: 1 vote of 2 appearances = 0.5; Paris 0."""
    p = pool("Paris", "Lyon")
    got = pick("comparative", p, b_rows(p, ((0, 1), "valid", (1,)), ((1, 0), "abstain", ())), SEED, 8)
    assert (got["option"], got["top_score"], got["guessed"], got["zero_vote"]) == (1, 0.5, False, None)


@pytest.mark.parametrize("statuses,kind", [(("abstain", "abstain"), ALL_ABSTAIN),
                                           (("abstain", "invalid"), ABSTAIN_AND_FAILED),
                                           (("truncated", "empty"), ALL_FAILED),
                                           (("invalid", "mixed"), ALL_FAILED)])
def test_a_pool_tied_at_zero_votes_gets_the_digest_pick_marked_guessed(statuses, kind):
    p = pool("Paris", "Lyon", tid="popqa:7")
    got = pick("comparative", p, b_rows(p, ((0, 1), statuses[0], ()), ((1, 0), statuses[1], ())), SEED, 8)
    want = min((0, 1), key=lambda i: tie_digest(SEED, "popqa:7", p["options"][i]["normal"]))
    assert got["option"] == want and got["top_score"] == 0
    assert got["guessed"] is True and got["zero_vote"] == kind and got["n_tied"] == 2


def test_a_single_option_pool_with_no_vote_is_a_guess_too():
    p = pool("Banjul")
    got = pick("comparative", p, b_rows(p, ((0,), "abstain", ())), SEED, 8)
    assert (got["option"], got["guessed"], got["zero_vote"]) == (0, True, ALL_ABSTAIN)


def test_an_empty_pool_gives_an_empty_prediction():
    p = pool()
    for method in ("binary", "comparative"):
        got = pick(method, p, [], SEED, 8)
        assert (got["option"], got["text"], got["normal"], got["top_score"]) == (None, None, None, None)
        assert (got["empty_pool"], got["guessed"], got["n_options"]) == (True, False, 0)


def test_rows_that_do_not_cover_the_pool_are_refused():
    """A missing record is an error (design 7.2), never a zero score."""
    p = pool("Paris", "Lyon")
    with pytest.raises(ValueError):
        pick("binary", p, a_rows(p, 1.0), SEED, 8)
    with pytest.raises(ValueError):
        pick("comparative", p, b_rows(p, ((0, 1), "valid", (0,))), SEED, 8)            # 1 window for 2 options
    with pytest.raises(ValueError):
        pick("binary", pool(), a_rows(p, 1.0), SEED, 8)                                # a row for an empty pool


def test_a_nan_score_is_refused():
    p = pool("Paris", "Lyon")
    with pytest.raises(ValueError):
        pick("binary", p, a_rows(p, float("nan"), 1.0), SEED, 8)


def test_frequency_takes_the_option_most_generations_wrote_with_the_same_tie_digest():
    """Design 7.5's same-pool control: an option's score is the number of distinct generations that wrote it over K;
    then the same top1 and tie digest; a frequency pick is never a guess."""
    p = pool("Paris", "Lyon", "Nice", tid="popqa:5")
    got = pick("frequency", p, a_rows(p, 3 / 8, 4 / 8, 1 / 8), SEED, None)
    assert (got["text"], got["top_score"], got["guessed"], got["zero_vote"]) == ("Lyon", 0.5, False, None)
    tie = pick("frequency", p, a_rows(p, 3 / 8, 3 / 8, 2 / 8), SEED, None)
    want = min((0, 1), key=lambda i: tie_digest(SEED, "popqa:5", p["options"][i]["normal"]))
    assert tie["option"] == want and tie["tie_broken"] is True and tie["guessed"] is False
