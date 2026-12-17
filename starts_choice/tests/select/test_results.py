"""A select run read back (``load_predictions``): per paper its part, the selected option numbers, the answer text, the
tau applied and the fold, exactly as written; and the refusals of a reader of files (a run of another step, an
incomplete run, a paper twice, another number of rows than run.json recorded)."""

import json

import pytest

from shared_core.common.runs import UpstreamError, run_ref

from starts_choice.select.pipeline import run_select
from starts_choice.select.results import PREDICTION_COLUMNS, PREDICTIONS_FILE, STEP, load_predictions

from select_world import MODEL, WORLD

REF = f"recognize/2026-12-17_{MODEL}_binary-k8-v1"


@pytest.fixture
def run(world, use_scores, select_exp):
    use_scores(world["people"])
    return run_select(select_exp(), scores=REF, shards=1)


def rows_of(run):
    return [json.loads(line) for line in (run / PREDICTIONS_FILE).read_text(encoding="utf-8").splitlines()]


def test_the_predictions_come_back_as_written(run):
    assert STEP == "select" and PREDICTIONS_FILE == "predictions.jsonl"
    got = load_predictions(run_ref(run))
    assert got["card"]["status"] == "complete"
    assert {"model", "pool_run", "papers_sha256"} <= set(got["card"]["settings"])
    rows = rows_of(run)
    assert [r["paper_id"] for r in rows] == list(got["predictions"])
    for r in rows:
        assert set(r) == set(PREDICTION_COLUMNS)
        p = got["predictions"][r["paper_id"]]
        assert {k: p[k] for k in ("part", "selected", "names", "text", "tau", "fold")} == {k: r[k] for k in ("part", "selected", "names", "text", "tau", "fold")}
    assert got["predictions"]["s1"] == {**got["predictions"]["s1"], "part": "test", "selected": [2], "names": ["Sue True"], "text": "Sue True", "tau": 3.0, "fold": None}
    assert load_predictions(run) == got                                      # a path reads the same run
    for col in ("paper_id", "part", "selected", "names", "text", "tau", "fold", "changed"):
        assert col in PREDICTION_COLUMNS and PREDICTION_COLUMNS[col]           # every column explained


def test_a_run_of_another_step_or_an_unfinished_run_is_refused(run, world):
    with pytest.raises(UpstreamError, match=STEP):
        load_predictions(world["people"])
    card = json.loads((run / "run.json").read_text())
    (run / "run.json").write_text(json.dumps({**card, "status": "started"}))
    with pytest.raises(UpstreamError, match="complete"):
        load_predictions(run)


def test_a_paper_twice_or_a_missing_row_is_refused(run):
    rows = rows_of(run)
    (run / PREDICTIONS_FILE).write_text("".join(json.dumps(r) + "\n" for r in [*rows, rows[0]]), encoding="utf-8")
    with pytest.raises(UpstreamError, match=rows[0]["paper_id"]):
        load_predictions(run)
    (run / PREDICTIONS_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows[:-1]), encoding="utf-8")
    with pytest.raises(UpstreamError, match=f"{len(WORLD) - 1}"):
        load_predictions(run)
