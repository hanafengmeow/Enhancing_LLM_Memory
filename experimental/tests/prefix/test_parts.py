"""The study prefix without the model: the bank's eligibility check, the prefix cut, the name keys, the three policies
and the equal-cost ordinary budget."""

import pytest

from experimental.prefix.allocate import allocate, matched_budget
from experimental.prefix.bank import cut_prefix, first_key, next_starts, pool_keys


def _s(t, rank):
    return {"token_id": t, "text": f"t{t}", "logp": -float(rank), "rank": rank}


def test_next_starts_follow_the_stored_ones_or_refuse():
    ranked = [_s(t, r) for t, r in zip((5, 9, 7, 3, 4), (1, 2, 4, 5, 9))]
    nxt = next_starts([{"token_id": 5}, {"token_id": 9}], ranked, 2)
    assert [(s["token_id"], s["eligible"], s["rank"]) for s in nxt] == [(7, 3, 4), (3, 4, 5)]
    with pytest.raises(ValueError):
        next_starts([{"token_id": 9}, {"token_id": 5}], ranked, 2)      # another order: another policy
    with pytest.raises(ValueError):
        next_starts([{"token_id": 5}], ranked, 9)


def test_cut_prefix_actions():
    assert cut_prefix([". B", ". Smith", "; J", "."], "length") == {"kept": 2, "action": "delimiter", "split": False}
    assert cut_prefix([". B", " Smith;", " J"], "length") == {"kept": 1, "action": "delimiter", "split": True}
    assert cut_prefix([" Lovelace", ""], "stop") == {"kept": 2, "action": "eos", "split": False}
    assert cut_prefix(["hn", " Sm"], "length")["action"] == "cap"           # "John Sm": its first name is unknown
    assert cut_prefix(["\nY"], "length")["kept"] == 0


def test_name_keys():
    assert first_key("Arthur N. Popper; Richard R. Fay") == first_key("A. Popper") == "popper_a"
    assert first_key("") is None
    assert pool_keys([("A. Popper; R. Fay", "stop"), ("John Smith", "stop")]) == {"popper_a", "fay_r", "smith_j"}


def _bank():
    # forward means descending with position, first keys: two seen in the pool, one unparsable
    keys = ["popper_a", "fay_r", None, "new_x", "new_y", "smith_j"]
    return [{"eligible": 33 + i, "forward_mean": -0.1 * i, "first_key": k} for i, k in enumerate(keys)]


def test_policies():
    a = allocate(_bank(), {"popper_a", "fay_r", "smith_j"}, 3, 11, "q1")
    assert a["score"] == [0, 1, 2]
    assert a["novelty"] == [3, 4, 0]           # the two unseen first, then the rest by forward mean
    assert a["unseen"] == 2 and a["novelty_changed"] == 2
    assert a["random"] == allocate(_bank(), set(), 3, 11, "q1")["random"]          # seeded by the question
    assert len(set(a["random"])) == 3
    with pytest.raises(ValueError):
        allocate(_bank(), set(), 9, 11, "q1")


def test_matched_budget():
    s = [{"prompt_tokens": 10, "new_tokens": 5}] * 4
    taken, cost, short = matched_budget(s, 31)
    assert len(taken) == 3 and cost == 45 and not short       # stops once the budget is reached
    taken, cost, short = matched_budget(s, 100)
    assert len(taken) == 4 and short
