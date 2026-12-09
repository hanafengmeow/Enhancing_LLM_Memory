"""results.py of the judge step: the README lists every column; the loader refuses a row whose lists do not fit."""

import json

import pytest

from shared_core.common.runs import UpstreamError

from popqa.judge.results import VERDICT_COLUMNS, VERDICTS_FILE, load_verdicts, run_readme


def test_the_readme_lists_every_column():
    text = run_readme({"run_id": "r", "status": "complete", "settings": {}, "expected": None, "written": {"judge": 1}})
    assert all(f"| {c} |" in text for c in VERDICT_COLUMNS)


def test_a_row_whose_lists_do_not_fit_is_refused(tmp_path):
    d = tmp_path / "judge" / "r"
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({"status": "complete"}))
    row = {"text_id": "popqa:1", "n_candidates": 2, "labels": ["answer"], "answers": [["x"], []], "how": ["rule", "rule"]}
    (d / VERDICTS_FILE).write_text(json.dumps(row) + "\n")
    with pytest.raises(UpstreamError, match="bad row"):
        load_verdicts(d)


def test_an_answer_list_that_does_not_fit_its_label_is_refused(tmp_path):
    d = tmp_path / "judge" / "r"
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({"status": "complete"}))
    row = {"text_id": "popqa:1", "n_candidates": 1, "labels": ["no_answer"], "answers": [["x"]], "how": ["rule"]}
    (d / VERDICTS_FILE).write_text(json.dumps(row) + "\n")
    with pytest.raises(UpstreamError, match="bad row"):
        load_verdicts(d)
