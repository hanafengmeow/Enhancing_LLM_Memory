"""Prediction 1's per-paper comparison on worked examples: a rescue that changes the first name to a true author, a
loss that replaces a true first name, a rescue that keeps the first name, and an empty answer."""

from experimental.first_step.analysis import compare, summarize

GOLD = ["Paola Flocchini", "Giuseppe Prencipe"]


def test_rescue_by_a_new_true_first_name():
    r = compare(GOLD, ("John Smith; Mary Jones", "stop"), ("Paola Flocchini; Giuseppe Prencipe", "stop"))
    assert r["status"] == "rescued" and r["first_changed"] and r["new_first_true"] and r["first_true_pos"] == 1


def test_loss_of_a_true_first_name():
    r = compare(GOLD, ("Paola Flocchini; Ann Other", "stop"), ("Edward Witten", "stop"))
    assert r["status"] == "lost" and r["first_changed"] and r["ref_first_true"] and not r["new_first_true"]


def test_rescue_that_keeps_the_first_name():
    r = compare(GOLD, ("John Smith; Mary Jones", "stop"), ("J. Smith; Giuseppe Prencipe", "stop"))
    assert r["status"] == "rescued" and not r["first_changed"] and r["first_true_pos"] == 2


def test_empty_answers_and_summary():
    r = compare(GOLD, ("", "stop"), ("", "stop"))
    assert r["status"] == "both0" and not r["first_changed"]
    rows = [{"k": "a", **compare(GOLD, ("John Smith", "stop"), ("Paola Flocchini", "stop"))},
            {"k": "a", **compare(GOLD, ("John Smith", "stop"), ("Bob Brown", "stop"))}]
    s = {x["status"]: x for x in summarize(rows, ("k",))}
    assert s["rescued"]["papers"] == 1 and s["both0"]["first_changed"] == 1.0


def test_recurrence_counts_off_target_mentions_apart_from_true_coauthors():
    from experimental.first_step.recurrence import recurrence
    papers = {"q": {"authors": ["Arthur Popper"], "field": "bio", "group": "known", "citation_bin": "0-2", "title": "fish hearing"},
              "o1": {"authors": ["Ann Lee"], "field": "bio", "group": "known", "citation_bin": "0-2", "title": "fish hearing loss"},
              "o2": {"authors": ["Arthur Popper"], "field": "bio", "group": "known", "citation_bin": "0-2", "title": "sound"},
              "x": {"authors": ["Zed Z"], "field": "math", "group": "known", "citation_bin": "0-2", "title": "fish hearing"}}
    base = {k: ("Bob Brown", "stop") for k in papers}
    push = {"q": ("Arthur N. Popper", "stop"), "o1": ("A. Popper; Ann Lee", "stop"), "o2": ("A. Popper", "stop"),
            "x": ("A. Popper", "stop")}
    rows = recurrence(papers, base, push, 1)
    assert {r["paper_id"] for r in rows} == {"q", "o1", "o2"}           # each recovers a true author under the push
    r = next(x for x in rows if x["paper_id"] == "q")
    assert "popper" in r["key"].lower()
    assert (r["field_questions"], r["push_off"], r["base_off"]) == (1, 1, 0)          # o1 only; x is another field
    assert (r["coauthor_questions"], r["push_co"]) == (1, 1)                           # o2: Popper is its author
    assert (r["near_questions"], r["push_near"]) == (1, 1)                             # o1 is the closest title


def test_a_second_copy_of_a_duplicated_true_author_is_recovered():
    """Gemini audit SC-1: the true list holds "Wei Wang" twice; the baseline names one copy, the push names both, so the
    push recovers one true author (the name matched to the second copy), where a set of the strings saw none."""
    from experimental.first_step.recurrence import recovered
    twins = ["Wei Wang", "Wei Wang", "Bo Li"]
    one, both = ("Wei Wang", "stop"), ("Wei Wang; Wen Wang", "stop")
    got = recovered(twins, one, both)
    assert len(got) == 1 and "wang" in next(iter(got)).lower()
    assert recovered(twins, both, both) == set() and recovered(twins, both, one) == set()
    assert len(recovered(twins, ("Zed Nobody", "stop"), ("Wei Wang; Bo Li", "stop"))) == 2
