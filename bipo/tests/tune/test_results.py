"""The tune runs' records: the README of each kind names its columns."""

from bipo.tune.results import ANSWER_COLUMNS, KIND_ANSWERS, KIND_SUMMARY, SUMMARY_COLUMNS, run_readme


def test_readmes_name_every_column():
    a = run_readme({"run_id": "r", "status": "complete", "settings": {"kind": KIND_ANSWERS, "layer": 24}})
    s = run_readme({"run_id": "r-summary", "status": "complete", "settings": {"kind": KIND_SUMMARY, "answers_run": "tune/r"}})
    assert all(f"| {c} |" in a for c in ANSWER_COLUMNS) and "layer 24" in a
    assert all(f"| {c} |" in s for c in SUMMARY_COLUMNS) and "tune/r" in s
