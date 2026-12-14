"""batches.py: the replies in the readers' scope are exported with their numbered paragraphs, in the papers' and
orders' order; the labels are read back only when every item has exactly one label that fits its reply."""

import json

import pytest

from analysis.common.replies import text_sha256
from analysis.final_answer.batches import INSTRUCTIONS, LabelError, export_batches, read_labels, scope_items

from .conftest import CUT_IN_EXPLANATION, GOOD, IN_SCOPE, REPLIES, SECOND_THOUGHT

IDS = ["p1", "p2", "p3", "p4", "p5", "p6"]
ABOUT = {"model": "qwen3-32b", "choose_tag": "n"}


def _questions():
    return {pid: [{"order": i, "generated_text": r[0] if isinstance(r, tuple) else r, "finish_reason": r[1] if isinstance(r, tuple) else "stop"}
                  for i, r in enumerate(replies)] for pid, replies in REPLIES.items()}


def _export(tmp_path, batch_size=2):
    return export_batches(scope_items(_questions(), IDS), tmp_path, batch_size, ABOUT)


def test_only_the_replies_with_extra_text_are_exported(tmp_path):
    items = scope_items(_questions(), IDS)
    assert [(it["paper_id"], it["order"]) for it in items] == IN_SCOPE
    assert items[0]["paragraphs"] == ["Ann Lee; Bo Park; Cy Diaz", "However, given the instruction, the answer is:", "Ann Lee"]
    assert items[0]["n_paragraphs"] == 3 and items[0]["text_sha256"] == text_sha256(SECOND_THOUGHT)
    assert items[3]["finish_reason"] == "length" and items[3]["text_sha256"] == text_sha256(CUT_IN_EXPLANATION[0])
    assert [(it["paper_id"], it["order"]) for it in scope_items(_questions(), ["p5", "p1"])] == [("p5", 0), ("p5", 1), ("p1", 1)]
    assert scope_items({}, IDS) == []                                              # papers that were not asked


def test_the_batches_number_the_items_and_the_paragraphs(tmp_path):
    m = _export(tmp_path)
    assert (m["batches"], m["batch_size"], len(m["items"])) == (3, 2, 5) and sorted(m["sha256"]) == [f"batch_00{n}.jsonl" for n in range(3)]
    assert m["about"] == ABOUT and len(m["instructions_sha256"]) == 64 and INSTRUCTIONS.is_file()
    assert m["items"][2] == {"paper_id": "p3", "order": 0, "finish_reason": "stop", "n_paragraphs": 2,
                             "text_sha256": text_sha256(REPLIES["p3"][0])}
    lines = [json.loads(line) for line in (tmp_path / "batch_001.jsonl").read_text().splitlines()]
    assert [line["item"] for line in lines] == [2, 3] and set(lines[0]) == {"item", "paper_id", "order", "run", "finish_reason", "paragraphs"}
    assert lines[0]["paragraphs"] == [{"n": 1, "text": "Flo Ward; Vic Marino (not in the list)"}, {"n": 2, "text": "Answer: Flo Ward"}]
    assert lines[1]["finish_reason"] == "length" and lines[1]["run"] == "n" and len(lines[1]["paragraphs"]) == 2
    assert json.loads((tmp_path / "manifest.json").read_text()) == m
    empty = export_batches([], tmp_path / "none", 2, ABOUT)                         # no reply needs a reader: no batch, no label
    assert empty["batches"] == 0 and read_labels(tmp_path / "none")[1] == []


def test_the_labels_come_back_with_their_replies(tmp_path, write_labels):
    _export(tmp_path)
    write_labels(tmp_path, GOOD[::-1])                                              # any order inside a file
    manifest, labels, lines = read_labels(tmp_path)
    assert [(r["paper_id"], r["order"], r["final"], r["cut_before_final"]) for r in labels] == [
        ("p1", 1, 3, False), ("p2", 0, "none", False), ("p3", 0, 2, False), ("p5", 0, 1, True), ("p5", 1, "none", False)]
    assert labels[3]["n_paragraphs"] == 2 and labels[3]["finish_reason"] == "length" and lines == GOOD and manifest["batches"] == 3


@pytest.mark.parametrize("change, message", [
    (lambda g: g[:4], "1 item\\(s\\) have no label \\(the first: \\[4\\]\\)"),
    (lambda g: [*g, g[1]], "item 1 is labelled twice"),
    (lambda g: [*g[:4], {**g[4], "item": 5}], "item 5 was not exported"),
    (lambda g: [{**g[0], "final": 4}, *g[1:]], "item 0 has 3 paragraph\\(s\\), its label names paragraph 4"),
    (lambda g: [{**g[0], "final": 0}, *g[1:]], "its label names paragraph 0"),
    (lambda g: [{**g[0], "final": "3"}, *g[1:]], "a line that is not"),
    (lambda g: [{**g[0], "final": "None"}, *g[1:]], "a line that is not"),
    (lambda g: [{**g[0], "final": True}, *g[1:]], "a line that is not"),
    (lambda g: [{**g[0], "cut_before_final": "no"}, *g[1:]], "a line that is not"),
    (lambda g: [{"item": 0, "final": 3}, *g[1:]], "a line that is not"),
    (lambda g: [{**g[0], "note": "sure"}, *g[1:]], "a line that is not"),
    (lambda g: [{**g[0], "cut_before_final": True}, *g[1:]], "item 0 is labelled cut_before_final, but its reply was not cut"),
    (lambda g: [{**g[0], "item": 2}, g[1], *g[3:]], "labels_000.jsonl: item 2 belongs to batch 1")])
def test_labels_that_do_not_fit_are_refused(tmp_path, write_labels, change, message):
    _export(tmp_path)
    write_labels(tmp_path, change(GOOD))
    if "belongs to batch" in message:
        (tmp_path / "labels_000.jsonl").write_text(json.dumps({**GOOD[0], "item": 2}) + "\n" + json.dumps(GOOD[1]) + "\n")
    with pytest.raises(LabelError, match=message):
        read_labels(tmp_path)


def test_a_missing_label_file_a_broken_line_and_a_changed_batch_are_refused(tmp_path, write_labels):
    _export(tmp_path)
    write_labels(tmp_path, GOOD)
    (tmp_path / "labels_002.jsonl").unlink()
    with pytest.raises(LabelError, match="labels_002.jsonl is missing: batch 2 was not read"):
        read_labels(tmp_path)
    (tmp_path / "labels_002.jsonl").write_text('{"item": 4, "final": "none", "cut_before_final": false\n')
    with pytest.raises(LabelError, match="a line that is no JSON"):
        read_labels(tmp_path)
    write_labels(tmp_path, GOOD)
    (tmp_path / "labels_001.jsonl").write_text((tmp_path / "labels_001.jsonl").read_text() + "\n\n")       # blank lines are no labels
    assert len(read_labels(tmp_path)[1]) == 5
    (tmp_path / "batch_001.jsonl").write_text("edited\n")
    with pytest.raises(LabelError, match="batch_001.jsonl is missing or changed since it was exported"):
        read_labels(tmp_path)
