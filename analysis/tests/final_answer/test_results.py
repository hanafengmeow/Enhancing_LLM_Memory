"""results.py: the labels are read back by paper and order; a run that is not complete, lacks its file, labels a reply
twice or holds another number of rows than it recorded is refused; the run of a tag is found whatever its date; the
run's README names every column."""

import json

import pytest
from shared_core.common.runs import UpstreamError
from starts_runs import label

from analysis.final_answer import results


def test_the_labels_are_read_back_by_paper_and_order(starts):
    rows = [label("p1", 1, "A; B\n\nA", 2), label("p2", 0, "A\nnone", "none")]
    ref = starts.labels("t", rows)
    got = results.load_labels(ref)
    assert got["labels"] == {("p1", 1): rows[0], ("p2", 0): rows[1]} and set(rows[0]) == set(results.LABEL_COLUMNS)
    assert got["card"]["written"] == {"labels": 2}
    assert results.run_of_tag("t", "qwen3-32b") == starts.root / "analysis" / "data" / "runs" / ref
    assert results.load_labels(starts.labels("empty", []))["labels"] == {}                  # no reply needed a reader


def test_what_is_not_a_complete_labels_run_is_refused(starts):
    rows = [label("p1", 1, "A; B\n\nA", 2)]
    d = starts.root / "analysis" / "data" / "runs" / starts.labels("t", rows)
    with pytest.raises(UpstreamError, match="no complete final_answer run"):
        results.load_labels("score/2026-12-14_qwen3-32b_t")
    (d / "labels.jsonl").write_text(json.dumps(rows[0]) + "\n" + json.dumps(rows[0]) + "\n")
    with pytest.raises(UpstreamError, match="paper p1, order 1 is labelled twice"):
        results.load_labels(d)
    (d / "labels.jsonl").write_text(json.dumps({**rows[0], "note": 1}) + "\n")
    with pytest.raises(UpstreamError, match="has not exactly the columns"):
        results.load_labels(d)
    (d / "labels.jsonl").write_text("")
    with pytest.raises(UpstreamError, match="0 labels, run.json recorded 1"):
        results.load_labels(d)
    (d / "labels.jsonl").unlink()
    with pytest.raises(UpstreamError, match="has no labels.jsonl"):
        results.load_labels(d)
    card = json.loads((d / "run.json").read_text())
    (d / "run.json").write_text(json.dumps({**card, "status": "started"}))
    with pytest.raises(UpstreamError, match="no complete final_answer run"):
        results.load_labels(d)


def test_the_run_of_a_tag_is_the_one_complete_run_whatever_its_date(starts):
    with pytest.raises(UpstreamError, match="0 complete runs tagged t under final_answer/ of model qwen3-32b"):
        results.run_of_tag("t", "qwen3-32b")
    first = starts.labels("t", [])
    starts.labels("t-v2", []), starts.labels("t", [], model="qwen2.5-72b")                   # another tag, another model
    assert results.run_of_tag("t", "qwen3-32b").name == first.split("/")[1]
    starts.labels("t", [], date="2026-12-15")
    with pytest.raises(UpstreamError, match="2 complete runs tagged t under final_answer/ of model qwen3-32b"):
        results.run_of_tag("t", "qwen3-32b")


def test_the_readme_names_every_column():
    text = results.run_readme({"run_id": "r", "status": "complete", "written": {"labels": 3}, "settings": {"scope_rule": "SCOPE"}})
    assert text.startswith("# r") and "SCOPE" in text and "`labels.jsonl`" in text and "`readers.jsonl`" in text
    assert all(f"| `{k}` |" in text for k in [*results.LABEL_COLUMNS, *results.READER_COLUMNS])
