"""The items each method's pass plans (recognize/passes.py), without a model: scheme A one item per candidate in paper
then pool order; scheme B one item per window of grouping.schedule keyed by the paper and K, its places mapped to the
candidates' ids and texts; an empty pool plans nothing. The rows the items become are tested end to end in
test_pipeline.py."""

from shared_core.recognition.grouping import schedule
from shared_core.recognition.schema import Candidate, Question

from starts_choice.recognize.passes import binary_pass, windows

NAMES = ["Ann Lee", "A. Lee", "Bo Park", "Quin Wrong", "Eve Stone", "Max Other", "Flo Ward", "Gus Hill", "Ned Stray",
         "Al Ames"]
QS = [Question("p1", {"title": "T", "year": 2001}, tuple(Candidate("p1", i + 1, t, i) for i, t in enumerate(NAMES))),
      Question("p4", {"title": "U", "year": 2002}),
      Question("p5", {"title": "V", "year": 2003}, (Candidate("p5", 1, "Ivy Chen", 0),))]
B = {"group_size": 8, "seed": 42}


def test_scheme_a_plans_one_item_per_candidate_in_paper_then_pool_order():
    items, key_of, row_key, _ = binary_pass({}, QS, None, None, None)
    assert [(it["question_id"], it["candidate_id"], it["text"]) for it in items] == \
        [("p1", i + 1, t) for i, t in enumerate(NAMES)] + [("p5", 1, "Ivy Chen")]
    assert key_of(items[1]) == ("p1", 2) and row_key({"paper_id": "p1", "candidate_id": 2}) == ("p1", 2)


def test_scheme_b_plans_the_balanced_windows_keyed_by_paper_and_k():
    """p1 (10 names): 10 windows of 8, every name 8 times; p4 (empty): none; p5 (1 name): one window of 1. Another K
    gives another schedule of the same balance."""
    got = windows(B, QS, 8)
    p1 = [w for w in got if w["paper_id"] == "p1"]
    assert [w["window"] for w in p1] == list(range(10)) and [w["members"] for w in p1] == [list(w) for w in schedule(10, 8, 42, "p1", 8)]
    assert all(w["candidate_ids"] == [p + 1 for p in w["members"]] and w["shown"] == [NAMES[p] for p in w["members"]] for w in p1)
    assert sorted(p for w in p1 for p in w["members"]) == sorted(list(range(10)) * 8)
    assert not [w for w in got if w["paper_id"] == "p4"]
    assert [w for w in got if w["paper_id"] == "p5"] == [{"paper_id": "p5", "window": 0, "members": [0], "candidate_ids": [1],
                                                          "shown": ["Ivy Chen"]}]
    assert [w["members"] for w in windows(B, QS, 16) if w["paper_id"] == "p1"] == [list(w) for w in schedule(10, 8, 42, "p1", 16)]
