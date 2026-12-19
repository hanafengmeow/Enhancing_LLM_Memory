"""Tests for format_changing.generate.results: loaders, schema checks, shard refusals, and README columns."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pytest
from shared_core.common.answer_runs.rows import RowSchemaError
from shared_core.common.config import data_root, runs_dir
from shared_core.common.files import write_jsonl
from shared_core.common.runs import UpstreamError

from format_changing.generate.results import GENERATION_COLUMNS, GEN_FILE, load_run, load_shards, run_readme


def _write_manifest(sha: str = "0" * 64) -> None:
    inputs_dir = data_root() / "data" / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    with open(inputs_dir / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "source", "sha256"])
        w.writerow(["x.jsonl", "test/x.jsonl", sha])


def _sample_row(item_id: str, batch_index: int = 0, **overrides) -> dict:
    row = {
        "item_id": item_id, "batch_index": batch_index, "cell": "nl_chat_0", "task": "paper",
        "suite": "track_b_paper", "shot_set": "zero_shot", "prompt_tokens": 12,
        "prompt_sha256": "f" * 64,
        "raw_text": "Ann Lee", "trimmed_text": "Ann Lee", "extracted_answer": "Ann Lee",
        "parse_status": "clean", "finish_reason": "stop", "stop_kind": "token",
        "stop_token_id": 151645, "matched_stop_str": None, "token_ids": [10, 11],
        "token_logps": [-0.5, -0.2], "n_scored": 2, "logp_sum": -0.7,
        "logp_mean": -0.35, "stop_logp": -0.1,
    }
    row.update(overrides)
    return row


def _make_run(
    name: str,
    rows: list[dict],
    *,
    status: str = "complete",
    settings: dict | None = None,
    written_override: int | None = None,
    git_commit: str = "abc123",
    input_sha: str = "0" * 64,
) -> Path:
    d = runs_dir("generate") / name
    d.mkdir(parents=True, exist_ok=True)
    write_jsonl(d / GEN_FILE, rows)
    card = {
        "run_id": name, "status": status,
        "settings": settings or {"task": "paper", "cell": "nl_chat_0", "model": "qwen3-32b", "shard": None, "n_items": len(rows)},
        "written": {"items": len(rows) if written_override is None else written_override},
        "inputs": [{"file": "x.jsonl", "sha256": input_sha}],
        "experiment": {"file": "exp.yaml"}, "git_commit": git_commit,
    }
    (d / "run.json").write_text(json.dumps(card), encoding="utf-8")
    return d


def test_load_run_and_refusals():
    _write_manifest("0" * 64)
    d = _make_run("2026-12-18_qwen3-32b_ok", [_sample_row("a"), _sample_row("b")])
    loaded = load_run(d, columns=("item_id", "extracted_answer"))
    assert set(loaded["rows"]) == {"a", "b"}
    assert set(loaded["rows"]["a"]) == {"item_id", "extracted_answer"}

    # Validation happens before column projection
    bad_val = _make_run("2026-12-18_qwen3-32b_badval", [_sample_row("a", extracted_answer="Wrong")])
    with pytest.raises(UpstreamError, match="extracted_answer"):
        load_run(bad_val, columns=("item_id",))

    dup = _make_run("2026-12-18_qwen3-32b_dup", [_sample_row("a"), _sample_row("a")])
    with pytest.raises(UpstreamError, match="duplicate"):
        load_run(dup)

    mismatch = _make_run("2026-12-18_qwen3-32b_mm", [_sample_row("a")], written_override=2)
    with pytest.raises(UpstreamError, match="recorded 2"):
        load_run(mismatch)

    partial = _make_run("2026-12-18_qwen3-32b_inc", [_sample_row("a")], status="started")
    with pytest.raises(UpstreamError, match="no complete"):
        load_run(partial)

    bad_row = _sample_row("a")
    del bad_row["parse_status"]
    bad = _make_run("2026-12-18_qwen3-32b_schema", [bad_row])
    with pytest.raises(RowSchemaError):
        load_run(bad)

    bad_manifest = _make_run("2026-12-18_qwen3-32b_man", [_sample_row("a")], input_sha="9" * 64)
    with pytest.raises(UpstreamError, match="sha256 mismatch"):
        load_run(bad_manifest)
    assert "a" in load_run(bad_manifest, verify_inputs=False)["rows"]


def test_load_shards_checks_settings_commit_and_coverage():
    _write_manifest("0" * 64)
    base = {"task": "paper", "cell": "bib3", "model": "qwen3-32b", "max_new_tokens": 96, "limit": 4}
    r_kw = {
        "cell": "bib3", "suite": "track_a_paper", "shot_set": "fewshot_main",
        "stop_kind": "string", "stop_token_id": None, "matched_stop_str": "},\n",
        "stop_logp": None, "raw_text": "Lee, Ann},\n", "trimmed_text": "Lee, Ann",
        "extracted_answer": "Ann Lee", "parse_status": "clean",
    }
    _make_run("2026-12-18_qwen3-32b_t-bib3-s1of2", [_sample_row("p0", **r_kw), _sample_row("p2", **r_kw)],
              settings={**base, "shard": {"k": 1, "n": 2}, "n_items": 2})
    _make_run("2026-12-18_qwen3-32b_t-bib3-s2of2", [_sample_row("p1", **r_kw), _sample_row("p3", **r_kw)],
              settings={**base, "shard": {"k": 2, "n": 2}, "n_items": 2})
    merged = load_shards(
        "t-bib3", 2, "qwen3-32b", ["p0", "p1", "p2", "p3"],
        expected_task="paper", expected_cell="bib3", expected_limit=4, check_limit=True,
    )
    assert sorted(merged["rows"]) == ["p0", "p1", "p2", "p3"]

    with pytest.raises(UpstreamError, match="expected 2"):
        load_shards("t-bib3", 2, "qwen3-32b", ["p1", "p0", "p2", "p3"])
    with pytest.raises(UpstreamError, match="task"):
        load_shards("t-bib3", 2, "qwen3-32b", ["p0", "p1", "p2", "p3"], expected_task="popqa")
    with pytest.raises(UpstreamError, match="cell"):
        load_shards("t-bib3", 2, "qwen3-32b", ["p0", "p1", "p2", "p3"], expected_cell="nl_chat_0")
    with pytest.raises(UpstreamError, match="limit"):
        load_shards("t-bib3", 2, "qwen3-32b", ["p0", "p1", "p2", "p3"], expected_limit=None, check_limit=True)

    _make_run("2026-12-18_qwen3-32b_diff-s1of2", [_sample_row("p0", **r_kw)],
              settings={**base, "max_new_tokens": 96, "shard": {"k": 1, "n": 2}, "n_items": 1})
    _make_run("2026-12-18_qwen3-32b_diff-s2of2", [_sample_row("p1", **r_kw)],
              settings={**base, "max_new_tokens": 64, "shard": {"k": 2, "n": 2}, "n_items": 1})
    with pytest.raises(UpstreamError, match="differ in settings"):
        load_shards("diff", 2, "qwen3-32b", ["p0", "p1"])

    _make_run("2026-12-18_qwen3-32b_cmt-s1of2", [_sample_row("p0", **r_kw)],
              settings={**base, "shard": {"k": 1, "n": 2}, "n_items": 1}, git_commit="aaa111")
    _make_run("2026-12-18_qwen3-32b_cmt-s2of2", [_sample_row("p1", **r_kw)],
              settings={**base, "shard": {"k": 2, "n": 2}, "n_items": 1}, git_commit="bbb222")
    with pytest.raises(UpstreamError, match="git_commit"):
        load_shards("cmt", 2, "qwen3-32b", ["p0", "p1"])

    _make_run("2026-12-18_qwen3-32b_wsh-s1of2", [_sample_row("p0", **r_kw)],
              settings={**base, "shard": {"k": 2, "n": 2}, "n_items": 1})
    _make_run("2026-12-18_qwen3-32b_wsh-s2of2", [_sample_row("p1", **r_kw)],
              settings={**base, "shard": {"k": 2, "n": 2}, "n_items": 1})
    with pytest.raises(UpstreamError, match="shard"):
        load_shards("wsh", 2, "qwen3-32b", ["p0", "p1"])

    _make_run("2026-12-18_qwen3-32b_wmod", [_sample_row("p0", **r_kw)],
              settings={**base, "model": "other-model", "shard": None, "n_items": 1})
    with pytest.raises(UpstreamError, match="model"):
        load_shards("wmod", 1, "qwen3-32b", ["p0"])


def test_readme_documents_all_generation_columns():
    readme_path = Path(__file__).resolve().parents[2] / "src" / "format_changing" / "generate" / "README.md"
    text = readme_path.read_text(encoding="utf-8")
    for section in ("## What it does", "## Reads", "## Writes", "## Metrics", "## How to run"):
        assert section in text
    section = re.search(r"^## Metrics\n(.*?)(?=^## |\Z)", text, re.S | re.M).group(1)
    documented = set(re.findall(r"^\|\s*`([^`]+)`\s*\|", section, re.M))
    assert "prompt_sha256" in GENERATION_COLUMNS
    assert set(GENERATION_COLUMNS) <= documented
    rendered = run_readme({"run_id": "r", "status": "complete", "settings": {}, "inputs": [], "written": {}})
    assert "parse_status" in rendered
