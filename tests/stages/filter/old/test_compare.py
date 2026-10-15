"""Comparing old-path filter runs (elm.stages.filter.old.compare); a saved comparison is a run of the stage."""

import json

import pandas as pd
import pytest

from elm.common import runs
from elm.common.config import prepared_dir
from elm.stages.filter.old import compare
from elm.stages.filter.results import COMPARISON_COLUMNS, COMPARISON_FILE

pytestmark = pytest.mark.skipif(not (prepared_dir() / "papers_9108.csv").exists(),
                                reason="data/prepared is empty: run scripts/prepare/build_questions.py first")


def test_saved_comparison_is_a_compare_run(tmp_dir, monkeypatch):
    monkeypatch.setattr(runs, "runs_dir", lambda stage: tmp_dir / "runs" / stage)
    table = pd.DataFrame([{c: 1 for c in COMPARISON_COLUMNS}]).set_index("run")
    out = compare.save_comparison(table, [tmp_dir / "runs" / "filter" / "2026-10-05_m_full"], "models")
    assert out.name == f"{runs.today()}_compare-models" and out.parent == tmp_dir / "runs" / "filter"
    assert tuple(pd.read_csv(out / COMPARISON_FILE).columns) == COMPARISON_COLUMNS
    card = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert card["status"] == "complete" and len(card["upstream_runs"]) == 1
    assert "comparison of filter runs" in (out / "README.md").read_text(encoding="utf-8")


def test_compare_runs_of_no_run_is_empty():
    assert compare.compare_runs([]).empty
