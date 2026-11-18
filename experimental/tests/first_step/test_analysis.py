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
