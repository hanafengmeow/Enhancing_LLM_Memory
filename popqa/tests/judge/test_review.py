"""review.py: what is exported to the subagents, how their answers come back, and every refusal."""

import json

import pytest

from popqa.judge.review import (ANSWERS_FILE, BATCH_FILE, MANIFEST, ReviewError, export_review, flagged, import_review,
                                selected, widened)

VERDICTS = {
    "popqa:1": {"text_id": "popqa:1", "n_candidates": 3, "labels": ["answer", "unsure", "no_answer"],
                "answers": [["Lyon"], [], []], "how": ["rule"] * 3},
    "popqa:2": {"text_id": "popqa:2", "n_candidates": 2, "labels": ["answer", "answer"],
                "answers": [["occupation: lawyer"], ["actor, singer, and manager"]], "how": ["rule"] * 2},
}
TEXTS = {"popqa:1": ["Lyon", "He was born in Lyon, France.", "I don't know"],
         "popqa:2": ["occupation: lawyer", "actor, singer, and manager"]}
QUESTIONS = {"popqa:1": "In what city was X born?", "popqa:2": "What is Y's occupation?"}


def test_flagged():
    assert flagged("unsure", []) and flagged("answer", ["occupation: lawyer"]) and flagged("answer", ["a, b and c"])
    assert not flagged("answer", ["Lyon"]) and not flagged("no_answer", []) and not flagged("answer", ["Washington, D.C."])


def export(tmp_path):
    return export_review(VERDICTS, TEXTS, QUESTIONS, tmp_path, batch_size=2, scope="flagged", base_run="judge/r")


def answer(tmp_path, lines_by_batch):
    for n, lines in enumerate(lines_by_batch):
        (tmp_path / ANSWERS_FILE.format(n)).write_text("".join(json.dumps(l) + "\n" for l in lines))


def test_the_unsure_and_the_unclean_answers_are_exported_with_their_question(tmp_path):
    m = export(tmp_path)
    assert m["items"] == [["popqa:1", 1], ["popqa:2", 0], ["popqa:2", 1]] and m["batches"] == 2
    first = [json.loads(l) for l in (tmp_path / BATCH_FILE.format(0)).read_text().splitlines()]
    assert first == [{"item": 0, "question": "In what city was X born?", "text": "He was born in Lyon, France."},
                     {"item": 1, "question": "What is Y's occupation?", "text": "occupation: lawyer"}]


def test_the_answers_come_back_checked_against_the_text(tmp_path):
    export(tmp_path)
    answer(tmp_path, [[{"item": 0, "label": "answer", "answers": ["Lyon"]},
                       {"item": 1, "label": "answer", "answers": ["attorney"]}],          # not in the text: dropped
                      [{"item": 2, "label": "several", "answers": ["actor", "singer", "manager"]}]])
    out, counts = import_review(VERDICTS, TEXTS, tmp_path)
    assert out["popqa:1"]["labels"] == ["answer", "answer", "no_answer"] and out["popqa:1"]["answers"][1] == ["Lyon"]
    assert out["popqa:1"]["how"] == ["rule", "subagent", "rule"]
    assert out["popqa:2"]["labels"] == ["unsure", "answer"] and out["popqa:2"]["answers"][1] == ["actor", "singer", "manager"]
    assert counts == {"items": 3, "answer": 2, "several": 1, "no_answer": 0, "copies_dropped": 1, "unresolved": 1,
                      "repeats_dropped": 0, "answer_with_aliases": 0}
    assert VERDICTS["popqa:1"]["labels"][1] == "unsure"            # the rules run's verdicts are not changed in place


def test_no_answer_from_a_subagent(tmp_path):
    export(tmp_path)
    answer(tmp_path, [[{"item": 0, "label": "no_answer", "answers": []}, {"item": 1, "label": "answer", "answers": ["lawyer"]}],
                      [{"item": 2, "label": "answer", "answers": ["actor"]}]])
    out, _ = import_review(VERDICTS, TEXTS, tmp_path)
    assert out["popqa:1"]["labels"][1] == "no_answer" and out["popqa:2"]["answers"] == [["lawyer"], ["actor"]]


@pytest.mark.parametrize("lines,match", [
    ([[{"item": 0, "label": "answer", "answers": ["Lyon"]}], []], "no answer line"),
    ([[{"item": 0, "label": "answer", "answers": ["Lyon"]}, {"item": 0, "label": "answer", "answers": ["Lyon"]}],
      [{"item": 2, "label": "answer", "answers": ["actor"]}]], "twice"),
    ([[{"item": 0, "label": "maybe", "answers": []}, {"item": 1, "label": "answer", "answers": ["lawyer"]}],
      [{"item": 2, "label": "answer", "answers": ["actor"]}]], "not {item"),
    ([[{"item": 0, "label": "answer", "answers": "Lyon"}, {"item": 1, "label": "answer", "answers": ["lawyer"]}],
      [{"item": 2, "label": "answer", "answers": ["actor"]}]], "not {item"),
])
def test_answer_files_that_do_not_fit_are_refused(tmp_path, lines, match):
    export(tmp_path)
    answer(tmp_path, lines)
    with pytest.raises(ReviewError, match=match):
        import_review(VERDICTS, TEXTS, tmp_path)


def test_a_missing_answers_file_or_a_changed_batch_is_refused(tmp_path):
    export(tmp_path)
    answer(tmp_path, [[{"item": 0, "label": "answer", "answers": ["Lyon"]}, {"item": 1, "label": "answer", "answers": ["lawyer"]}]])
    with pytest.raises(ReviewError, match="missing"):
        import_review(VERDICTS, TEXTS, tmp_path)
    (tmp_path / BATCH_FILE.format(0)).write_text("changed\n")
    with pytest.raises(ReviewError, match="changed"):
        import_review(VERDICTS, TEXTS, tmp_path)


@pytest.mark.parametrize("answer", ["Bobbie Wygand and Randal Kleiser", "synth-pop or new wave", "Roz & Henry Zebrowski",
                                    "in Romania", "capital of Egypt", "B: reality television", "T Czech Republic",
                                    "football (soccer)", "No official capital", "Unknown (not a recognized place)",
                                    "Answer only:", "None provided", "electronic/techno", "Washington, D.C."])
def test_the_wide_scope_marks_the_audit_s_differences(answer):
    """The answers the audit of 2026-12-09 found the rules got wrong (docs/designdoc.md), each read in the wide pass."""
    assert widened("answer", [answer], "rule")


@pytest.mark.parametrize("answer", ["Lyon", "Sigmund Freud", "The Beatles", "Andorra", "Oregon", "Annapolis", "Nora"])
def test_the_wide_scope_leaves_a_plain_answer(answer):
    """No false hit on a word inside another (and in Andorra, or in Oregon, no in Annapolis or Nora)."""
    assert not widened("answer", [answer], "rule")


def test_the_wide_scope_reads_rule_answers_only():
    assert not widened("answer", ["a and b"], "subagent") and not widened("no_answer", [], "rule")
    assert not widened("unsure", [], "rule")
    assert selected("flagged", "unsure", [], "rule") and not selected("wide", "unsure", [], "rule")
    with pytest.raises(ValueError, match="scope"):
        selected("all", "answer", ["a"], "rule")


def test_a_wide_export_skips_what_a_subagent_read_and_records_its_scope(tmp_path):
    verdicts = {"popqa:3": {"text_id": "popqa:3", "n_candidates": 4, "labels": ["answer", "answer", "answer", "unsure"],
                            "answers": [["Romania"], ["in Romania"], ["A and B"], []], "how": ["rule", "rule", "subagent", "rule"]}}
    texts = {"popqa:3": ["Romania", "in Romania", "A and B", "hmm"]}
    m = export_review(verdicts, texts, {"popqa:3": "In what country is X?"}, tmp_path, batch_size=5, scope="wide", base_run="judge/s")
    assert m["items"] == [["popqa:3", 1]] and m["scope"] == "wide"
    assert json.loads((tmp_path / MANIFEST).read_text())["scope"] == "wide"
    (tmp_path / ANSWERS_FILE.format(0)).write_text(json.dumps({"item": 0, "label": "answer", "answers": ["Romania"]}) + "\n")
    out, counts = import_review(verdicts, texts, tmp_path)
    assert out["popqa:3"]["answers"] == [["Romania"], ["Romania"], ["A and B"], []]
    assert out["popqa:3"]["how"] == ["rule", "subagent", "subagent", "rule"] and counts["items"] == 1


def test_x_is_not_found_in_every_text(tmp_path):
    """Code review of 9726f52e, P2: the sentinel of occurs_in made "X" a word of every text, so this copy was kept."""
    export(tmp_path)
    answer(tmp_path, [[{"item": 0, "label": "answer", "answers": ["X"]}, {"item": 1, "label": "answer", "answers": ["lawyer"]}],
                      [{"item": 2, "label": "answer", "answers": ["actor"]}]])
    out, counts = import_review(VERDICTS, TEXTS, tmp_path)
    assert out["popqa:1"]["labels"][1] == "unsure" and counts["copies_dropped"] == 1 and counts["unresolved"] == 1


def test_one_answer_is_kept_once_and_names_of_one_thing_are_counted(tmp_path):
    texts = {**TEXTS, "popqa:2": ["occupation: lawyer", "actor, Actor, singer, and manager"]}
    export(tmp_path)
    answer(tmp_path, [[{"item": 0, "label": "answer", "answers": ["Lyon", "France"]},
                       {"item": 1, "label": "answer", "answers": ["lawyer"]}],
                      [{"item": 2, "label": "several", "answers": ["actor", "Actor", "actor", "singer"]}]])
    out, counts = import_review(VERDICTS, texts, tmp_path)
    assert out["popqa:2"]["answers"][1] == ["actor", "singer"] and counts["repeats_dropped"] == 2
    assert out["popqa:1"]["answers"][1] == ["Lyon", "France"] and counts["answer_with_aliases"] == 1


@pytest.mark.parametrize("line", [{"item": 0, "label": "no_answer", "answers": ["Lyon"]},
                                  {"item": 0, "label": "answer", "answers": []},
                                  {"item": 0, "label": "answer", "answers": [" "]},
                                  {"item": 0, "label": "several", "answers": ["Lyon"]}])
def test_answers_that_contradict_the_label_are_refused(tmp_path, line):
    export(tmp_path)
    answer(tmp_path, [[line, {"item": 1, "label": "answer", "answers": ["lawyer"]}],
                      [{"item": 2, "label": "answer", "answers": ["actor"]}]])
    with pytest.raises(ReviewError, match="contradict"):
        import_review(VERDICTS, TEXTS, tmp_path)


def test_an_item_number_that_is_a_boolean_is_refused(tmp_path):
    export(tmp_path)
    answer(tmp_path, [[{"item": 0, "label": "answer", "answers": ["Lyon"]}, {"item": True, "label": "answer", "answers": ["lawyer"]}],
                      [{"item": 2, "label": "answer", "answers": ["actor"]}]])
    with pytest.raises(ReviewError, match="not {item"):
        import_review(VERDICTS, TEXTS, tmp_path)


# The batch files against the manifest (the reviewer, 2026-12-17): every item of the manifest in exactly one batch
# line, in range, none twice, none negative, none missing; and (check_items) each line holds the question and the
# text of the (text id, candidate) the manifest records for it. A batch rewritten with its sha256 updated stands for a
# bad export, which the sha256 check alone cannot see.

def _rewrite_batch(tmp_path, n, change):
    from shared_core.common.files import sha256_file
    f = tmp_path / BATCH_FILE.format(n)
    lines = change([json.loads(l) for l in f.read_text().splitlines()])
    f.write_text("".join(json.dumps(l) + "\n" for l in lines))
    m = json.loads((tmp_path / MANIFEST).read_text())
    m["sha256"][BATCH_FILE.format(n)] = sha256_file(f)
    (tmp_path / MANIFEST).write_text(json.dumps(m))
    return m


def _answered_export(tmp_path):
    m = export(tmp_path)
    answer(tmp_path, [[{"item": 0, "label": "no_answer", "answers": []}, {"item": 1, "label": "no_answer", "answers": []}],
                      [{"item": 2, "label": "no_answer", "answers": []}]])
    return m


@pytest.mark.parametrize("change,match", [
    (lambda ls: [ls[0], {**ls[1], "item": 0}], "twice"),                  # a duplicate item
    (lambda ls: [{**ls[0], "item": -1}, ls[1]], "range"),                 # a negative index
    (lambda ls: [ls[0], {**ls[1], "item": 7}], "range"),                  # an index past the manifest
    (lambda ls: ls[:1], "missing"),                                       # an item with no batch line
])
def test_batch_lines_that_do_not_match_the_manifest_one_to_one_are_refused(tmp_path, change, match):
    _answered_export(tmp_path)
    _rewrite_batch(tmp_path, 0, change)
    with pytest.raises(ReviewError, match=match):
        import_review(VERDICTS, TEXTS, tmp_path)


@pytest.mark.parametrize("field", ["text", "question"])
def test_a_batch_line_altered_from_its_candidate_is_refused(tmp_path, field):
    from popqa.judge.review import check_items
    _answered_export(tmp_path)
    check_items(tmp_path, json.loads((tmp_path / MANIFEST).read_text()), TEXTS, QUESTIONS)     # the control: unchanged
    m = _rewrite_batch(tmp_path, 1, lambda ls: [{**ls[0], field: ls[0][field] + " (edited)"}])
    with pytest.raises(ReviewError, match="do not fit"):
        check_items(tmp_path, m, TEXTS, QUESTIONS)
