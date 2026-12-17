"""results.py of the select step: ``load_predictions`` reads a complete select run by qid and refuses an incomplete run
or a qid held twice; the README lists every column."""

import gzip
import json

import pytest

from shared_core.common.files import iter_jsonl_resume, stored_path
from shared_core.common.runs import UpstreamError, run_ref

from popqa.common.pool_candidates import popqa_texts
from popqa.select.pipeline import run_select
from popqa.select.results import PREDICTION_COLUMNS, PREDICTIONS_FILE, load_predictions, run_readme

from .conftest import POOL

OPTS = [["Paris", "Lyon"], [], ["Banjul"], ["a", "b", "c"], ["red", "blue"]]
SCORES = [[-1.0, 2.0], [], [0.5], [0.1, 0.1, -2.0], [3.0, -3.0]]


def test_load_predictions_reads_a_select_run_by_qid(fake_recognize):
    ref = fake_recognize("binary", OPTS, scores=SCORES)
    run = run_select("select_v1.yaml", ref, 1)
    got = load_predictions(run_ref(run))
    assert got["settings"]["pool"] == POOL
    assert set(got["rows"]) == {q for t in popqa_texts(5) for q in t["qids"]}


def test_load_predictions_refuses_an_incomplete_run_or_a_qid_twice(fake_recognize):
    ref = fake_recognize("binary", OPTS, scores=SCORES)
    run = run_select("select_v1.yaml", ref, 1)
    rows = list(iter_jsonl_resume(run / PREDICTIONS_FILE))
    stored_path(run / PREDICTIONS_FILE).unlink()
    with gzip.open(str(run / PREDICTIONS_FILE) + ".gz", "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows + rows[:1])
    with pytest.raises(UpstreamError):
        load_predictions(run_ref(run))
    card = run / "run.json"                                   # by hand: write_run_card refuses a finished run
    card.write_text(json.dumps({**json.loads(card.read_text()), "status": "started"}), encoding="utf-8")
    with pytest.raises(UpstreamError):
        load_predictions(run_ref(run))


def test_the_readme_lists_every_column():
    text = run_readme({"run_id": "r", "status": "complete", "settings": {}, "written": {"select": 1}})
    assert all(f"| {c} |" in text for c in PREDICTION_COLUMNS)
