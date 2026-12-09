"""review.py: what is exported to the subagents, how their answers come back, and every refusal."""

import json

import pytest

from popqa.judge.review import (ANSWERS_FILE, BATCH_FILE, ReviewError, export_review, flagged, import_review)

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
    return export_review(VERDICTS, TEXTS, QUESTIONS, tmp_path, batch_size=2)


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
    assert counts == {"items": 3, "answer": 2, "several": 1, "no_answer": 0, "copies_dropped": 1, "unresolved": 1}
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
