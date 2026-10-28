"""answer_run.py: rows written short of the expectation do not complete a run."""

import json

import pytest

from gen_select.common import answer_run


def test_rows_written_short_of_the_expectation_do_not_complete_a_run(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    answer_run.write_run_card(run, expected={"sample": 3})
    (run / "samples.jsonl").write_text(json.dumps({"paper_id": "x"}) + "\n", encoding="utf-8")
    with pytest.raises(answer_run.RunConfigError):
        answer_run.finish_run("sample", run, "samples.jsonl", True, lambda card: "")
