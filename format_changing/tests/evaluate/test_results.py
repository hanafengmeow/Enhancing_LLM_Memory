"""Tests for format_changing.evaluate.results: column coverage, loaders, and refusals."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from shared_core.common.config import runs_dir
from shared_core.common.runs import UpstreamError

from format_changing.evaluate.results import (
    EXTERNAL_RECONCILIATION_FILE,
    SUMMARY_FILE,
    WRITTEN_COLUMNS,
    load_evaluate_run,
    load_table,
    run_readme,
)
from format_changing.evaluate.tables import EXTERNAL_RECONCILIATION_COLUMNS, SUMMARY_COLUMNS, write_csv


def test_readme_documents_every_written_column():
    assert EXTERNAL_RECONCILIATION_FILE in WRITTEN_COLUMNS
    assert WRITTEN_COLUMNS[EXTERNAL_RECONCILIATION_FILE] == EXTERNAL_RECONCILIATION_COLUMNS
    readme = Path(__file__).resolve().parents[2] / "src" / "format_changing" / "evaluate" / "README.md"
    text = readme.read_text(encoding="utf-8")
    for section in ("## What it does", "## Reads", "## Writes", "## Metrics", "## How to run"):
        assert section in text
    section = re.search(r"^## Metrics\n(.*?)(?=^## |\Z)", text, re.S | re.M).group(1)
    documented = set(re.findall(r"^\|\s*`([^`]+)`\s*\|", section, re.M))
    missing = {f"{fn}:{col}" for fn, cols in WRITTEN_COLUMNS.items() for col in cols if col not in documented}
    assert not missing, f"undocumented columns: {sorted(missing)}"
    for token in ("citations_le_32", "s_pop<100", "main_text", "3,180", "3,159"):
        assert token in text, f"README missing expected documentation token: {token}"


def test_load_evaluate_run_and_refusals():
    d = runs_dir("evaluate") / "2026-12-18_qwen3-32b_eval-ok"
    d.mkdir(parents=True)
    row = {c: "" for c in SUMMARY_COLUMNS}
    row.update({"suite": "track_b_paper", "cohort": "all_9108", "cell": "nl_chat_0", "n": 1})
    write_csv(d / SUMMARY_FILE, SUMMARY_COLUMNS, [row])
    ext_row = {c: "" for c in EXTERNAL_RECONCILIATION_COLUMNS}
    ext_row.update({"task": "paper", "cohort": "all_9108", "cell": "nl_chat_0", "external_baseline": "step1_stored_greedy", "status": "available", "n": 1})
    write_csv(d / EXTERNAL_RECONCILIATION_FILE, EXTERNAL_RECONCILIATION_COLUMNS, [ext_row])
    card = {"run_id": d.name, "status": "complete", "settings": {"task": "paper", "model": "qwen3-32b"}, "written_tables": [SUMMARY_FILE, EXTERNAL_RECONCILIATION_FILE]}
    (d / "run.json").write_text(json.dumps(card), encoding="utf-8")

    loaded = load_evaluate_run(d)
    assert loaded["card"]["settings"]["model"] == "qwen3-32b"
    assert len(loaded["tables"]["summary"]) == 1
    assert len(loaded["tables"]["external_reconciliation"]) == 1
    assert load_table(d, "missing.csv") == []
    assert SUMMARY_FILE in run_readme(card)

    inc = runs_dir("evaluate") / "2026-12-18_qwen3-32b_eval-inc"
    inc.mkdir(parents=True)
    (inc / "run.json").write_text(json.dumps({**card, "status": "started"}), encoding="utf-8")
    with pytest.raises(UpstreamError, match="no complete"):
        load_evaluate_run(inc)
