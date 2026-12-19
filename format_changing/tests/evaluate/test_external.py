"""Unit tests for format_changing.evaluate.external."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from shared_core.common.runs import UpstreamError

from format_changing.evaluate.external import (
    _POPQA_PROMPT_SHA256,
    _POPQA_TSV_SHA256,
    load_popqa_combined_outside_greedy,
    load_starts_choice_greedy,
    reconcile_paper_external,
    reconcile_popqa_external,
)
from format_changing.evaluate.scoring import score_paper_item, score_popqa_item
from format_changing.evaluate.tables import EXTERNAL_RECONCILIATION_COLUMNS


def _write_run(folder: Path, card: dict, rows: list[dict] | None = None, *, compressed: bool = True) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run.json").write_text(json.dumps(card), encoding="utf-8")
    if rows is not None:
        payload = "".join(json.dumps(r) + "\n" for r in rows).encode("utf-8")
        if compressed:
            with gzip.open(folder / "greedy.jsonl.gz", "wb") as f:
                f.write(payload)
        else:
            (folder / "greedy.jsonl").write_bytes(payload)
    return folder


def _popqa_card(k: int, *, git_commit: str = "abc123", prompt_sha: str = _POPQA_PROMPT_SHA256,
                tsv_sha: str = _POPQA_TSV_SHA256) -> dict:
    return {
        "status": "complete",
        "git_commit": git_commit,
        "inputs": [{"file": "test.tsv", "sha256": tsv_sha}],
        "settings": {
            "model": "qwen3-32b",
            "prompt_file": "open_question_combined_outside.json",
            "prompt_sha256": prompt_sha,
            "shard": {"k": k, "n": 4},
        },
    }


def _starts_card(*, model: str = "qwen3-32b", git_commit: str = "def456", shard: dict | None = None) -> dict:
    settings: dict = {"model": model, "max_new_tokens": 64}
    if shard is not None:
        settings["shard"] = shard
    return {"status": "complete", "git_commit": git_commit, "settings": settings}


def _write_popqa_shards(base: Path, ks=(1, 2, 3, 4), *, omit_rows_k: int | None = None, plain_k: int | None = None) -> None:
    for k in ks:
        rows = None if k == omit_rows_k else [{"text_id": f"t{k}", "text": f"ans{k}"}]
        _write_run(
            base / f"2026-12-09_qwen3-32b_greedy-all.shard{k}of4",
            _popqa_card(k),
            rows,
            compressed=(k != plain_k),
        )


class TestPopQACombinedOutsideLoader:
    def test_not_applicable_for_non_qwen3_32b(self, tmp_path):
        res = load_popqa_combined_outside_greedy(tmp_path, "llama-3.1-8b", ["t1"])
        assert res["baseline"] == "popqa_15shot_combined_outside"
        assert res["status"] == "not_applicable"
        assert res["runs"] == []
        assert res["rows"] is None
        assert "qwen3-32b" in res["reason"]

    def test_available_four_shards_compressed_and_plain(self, tmp_path):
        _write_popqa_shards(tmp_path / "popqa" / "data" / "runs" / "greedy", plain_k=2)
        res = load_popqa_combined_outside_greedy(tmp_path, "qwen3-32b", ["t1", "t3", "t4"])
        assert res["baseline"] == "popqa_15shot_combined_outside"
        assert res["status"] == "available"
        assert res["reason"] == ""
        assert len(res["runs"]) == 4
        assert res["rows"] == {"t1": "ans1", "t3": "ans3", "t4": "ans4"}

    def test_filters_multidataset_and_rejects_bad_shas(self, tmp_path):
        base = tmp_path / "popqa" / "data" / "runs" / "greedy"
        for k in (1, 2, 3, 4):
            _write_run(
                base / f"2026-12-09_qwen3-32b_greedy-all.shard{k}of4",
                _popqa_card(k),
                [{"text_id": f"popqa:{k}", "text": f"p{k}"}, {"text_id": f"entityqa:{k}", "text": f"e{k}"}],
            )
        res = load_popqa_combined_outside_greedy(tmp_path, "qwen3-32b", ["popqa:1", "popqa:4"])
        assert res["status"] == "available" and res["rows"] == {"popqa:1": "p1", "popqa:4": "p4"}
        # Bad prompt_sha256
        _write_run(base / "2026-12-09_qwen3-32b_greedy-all.shard1of4", _popqa_card(1, prompt_sha="0" * 64), [{"text_id": "popqa:1", "text": "p1"}])
        assert load_popqa_combined_outside_greedy(tmp_path, "qwen3-32b", ["popqa:1"])["status"] == "unavailable"
        # Bad test.tsv sha256
        _write_run(base / "2026-12-09_qwen3-32b_greedy-all.shard1of4", _popqa_card(1, tsv_sha="f" * 64), [{"text_id": "popqa:1", "text": "p1"}])
        assert "sha256" in load_popqa_combined_outside_greedy(tmp_path, "qwen3-32b", ["popqa:1"])["reason"]

    def test_unavailable_when_jsonl_gz_missing(self, tmp_path):
        _write_popqa_shards(tmp_path / "popqa" / "data" / "runs" / "greedy", omit_rows_k=2)
        res = load_popqa_combined_outside_greedy(tmp_path, "qwen3-32b", ["t1"])
        assert res["status"] == "unavailable"
        assert res["rows"] is None
        assert "shard2of4" in res["reason"]

    def test_unavailable_when_shard_3_missing(self, tmp_path):
        _write_popqa_shards(tmp_path / "popqa" / "data" / "runs" / "greedy", ks=(1, 2, 4))
        res = load_popqa_combined_outside_greedy(tmp_path, "qwen3-32b", ["t1"])
        assert res["status"] == "unavailable"
        assert res["rows"] is None
        assert "3" in res["reason"]

    def test_unavailable_when_expected_text_id_missing(self, tmp_path):
        _write_popqa_shards(tmp_path / "popqa" / "data" / "runs" / "greedy")
        res = load_popqa_combined_outside_greedy(tmp_path, "qwen3-32b", ["t1", "t99", "t100"])
        assert res["status"] == "unavailable"
        assert res["rows"] is None
        assert "2" in res["reason"]

    def test_conflicting_duplicate_shard_raises_upstream_error(self, tmp_path):
        base = tmp_path / "popqa" / "data" / "runs" / "greedy"
        _write_popqa_shards(base)
        _write_run(
            base / "2026-12-10_qwen3-32b_greedy-all.shard1of4",
            _popqa_card(1, git_commit="commitB"),
            [{"text_id": "t1", "text": "ans1"}],
        )
        with pytest.raises(UpstreamError):
            load_popqa_combined_outside_greedy(tmp_path, "qwen3-32b", ["t1"])

    def test_duplicate_text_id_across_shards_raises_upstream_error(self, tmp_path):
        base = tmp_path / "popqa" / "data" / "runs" / "greedy"
        for k in range(1, 5):
            tid = "dup" if k in (1, 2) else f"t{k}"
            _write_run(
                base / f"2026-12-09_qwen3-32b_greedy-all.shard{k}of4",
                _popqa_card(k),
                [{"text_id": tid, "text": f"ans{k}"}],
            )
        with pytest.raises(UpstreamError):
            load_popqa_combined_outside_greedy(tmp_path, "qwen3-32b", ["dup"])


class TestStartsChoiceGreedyLoader:
    def test_unsharded_available(self, tmp_path):
        base = tmp_path / "starts_choice" / "data" / "runs" / "greedy"
        _write_run(
            base / "2026-12-01_qwen3-32b_greedy-all-v3",
            _starts_card(model="qwen3-32b"),
            [
                {"paper_id": "p1", "text": "Ada Lovelace", "finish_reason": "stop"},
                {"paper_id": "p2", "text": "Grace Hopper", "finish_reason": "length"},
            ],
        )
        res = load_starts_choice_greedy(tmp_path, "qwen3-32b", ["p1", "p2"])
        assert res["baseline"] == "starts_choice_greedy"
        assert res["status"] == "available"
        assert len(res["runs"]) == 1
        assert res["rows"] == {
            "p1": {"text": "Ada Lovelace", "finish_reason": "stop"},
            "p2": {"text": "Grace Hopper", "finish_reason": "length"},
        }

    def test_sharded_2of2_available(self, tmp_path):
        base = tmp_path / "starts_choice" / "data" / "runs" / "greedy"
        for k in (1, 2):
            _write_run(
                base / f"2026-12-02_qwen3-32b_greedy-all-v3-s{k}of2",
                _starts_card(model="qwen3-32b", shard={"k": k, "n": 2}),
                [{"paper_id": f"p{k}", "text": f"Author {k}", "finish_reason": "stop"}],
            )
        res = load_starts_choice_greedy(tmp_path, "qwen3-32b", ["p1", "p2"])
        assert res["status"] == "available"
        assert len(res["runs"]) == 2
        assert res["rows"] == {
            "p1": {"text": "Author 1", "finish_reason": "stop"},
            "p2": {"text": "Author 2", "finish_reason": "stop"},
        }

    def test_sharded_mismatched_commit_raises_upstream_error(self, tmp_path):
        base = tmp_path / "starts_choice" / "data" / "runs" / "greedy"
        for k, commit in ((1, "c1"), (2, "c2")):
            _write_run(
                base / f"2026-12-02_qwen3-32b_greedy-all-v3-s{k}of2",
                _starts_card(model="qwen3-32b", git_commit=commit, shard={"k": k, "n": 2}),
                [{"paper_id": f"p{k}", "text": f"Author {k}", "finish_reason": "stop"}],
            )
        with pytest.raises(UpstreamError):
            load_starts_choice_greedy(tmp_path, "qwen3-32b", ["p1", "p2"])

    def test_unavailable_missing_folder(self, tmp_path):
        res = load_starts_choice_greedy(tmp_path, "qwen3-32b", ["p1"])
        assert res["baseline"] == "starts_choice_greedy"
        assert res["status"] == "unavailable"
        assert res["rows"] is None
        assert res["runs"] == []

    def test_unavailable_missing_jsonl_gz(self, tmp_path):
        base = tmp_path / "starts_choice" / "data" / "runs" / "greedy"
        _write_run(base / "2026-12-01_qwen3-32b_greedy-all-v3", _starts_card(), rows=None)
        res = load_starts_choice_greedy(tmp_path, "qwen3-32b", ["p1"])
        assert res["status"] == "unavailable"
        assert res["rows"] is None
        assert "greedy.jsonl" in res["reason"]

    def test_unavailable_incomplete_shard_set(self, tmp_path):
        base = tmp_path / "starts_choice" / "data" / "runs" / "greedy"
        _write_run(
            base / "2026-12-02_qwen3-32b_greedy-all-v3-s1of2",
            _starts_card(shard={"k": 1, "n": 2}),
            [{"paper_id": "p1", "text": "Author 1", "finish_reason": "stop"}],
        )
        res = load_starts_choice_greedy(tmp_path, "qwen3-32b", ["p1"])
        assert res["status"] == "unavailable"
        assert res["rows"] is None
        assert "2" in res["reason"]


class TestExternalReconciliation:
    def test_reconcile_paper_external_available_and_unavailable(self):
        cell_scores = [
            score_paper_item(["Ada Lovelace", "Charles Babbage"], "Ada Lovelace", "stop"),
            score_paper_item(["Grace Hopper"], "Alan Turing", "stop"),
        ]
        ext_scores = [
            score_paper_item(["Ada Lovelace", "Charles Babbage"], "Ada Lovelace", "stop"),
            score_paper_item(["Grace Hopper"], "Grace Hopper", "stop"),
        ]
        row = reconcile_paper_external(
            "all_9108", "bib3", "starts_choice_greedy", cell_scores, ext_scores, status="available"
        )
        assert tuple(row.keys()) == EXTERNAL_RECONCILIATION_COLUMNS
        assert row["task"] == "paper"
        assert row["n"] == 2
        assert row["cell_primary"] == pytest.approx(0.25)
        assert row["external_primary"] == pytest.approx(0.75)
        assert row["diff_primary"] == pytest.approx(-0.5)
        assert row["exact_text_match_count"] == 1
        assert row["exact_text_match_rate"] == pytest.approx(0.5)
        assert (row["retained"], row["recovered"], row["lost"]) == (1, 0, 1)
        assert row["oracle_union"] == pytest.approx(1.0)

        unavail = reconcile_paper_external(
            "all_9108", "bib3", "starts_choice_greedy", cell_scores, None,
            status="unavailable", reason="missing greedy.jsonl.gz",
        )
        assert unavail["status"] == "unavailable"
        assert unavail["cell_primary"] == pytest.approx(0.25)
        assert unavail["external_primary"] is None
        assert unavail["retained"] is None
        assert unavail["oracle_union"] is None

    def test_reconcile_popqa_external_available_and_unavailable(self):
        q1 = {"question": "Where?", "possible_answers": ["Paris"]}
        q2 = {"question": "Who?", "possible_answers": ["Ada"]}
        cell_scores = [score_popqa_item(q1, "Paris"), score_popqa_item(q2, "Bob")]
        ext_scores = [score_popqa_item(q1, "London"), score_popqa_item(q2, "Ada")]
        row = reconcile_popqa_external(
            "all", "json_raw_3", "popqa_15shot_combined_outside",
            cell_scores, ext_scores, status="available",
        )
        assert tuple(row.keys()) == EXTERNAL_RECONCILIATION_COLUMNS
        assert row["task"] == "popqa"
        assert row["cell_primary"] == pytest.approx(0.5)
        assert row["external_primary"] == pytest.approx(0.5)
        assert row["diff_primary"] == pytest.approx(0.0)
        assert row["exact_text_match_count"] == 0
        assert (row["retained"], row["recovered"], row["lost"]) == (0, 1, 1)
        assert row["oracle_union"] == pytest.approx(1.0)

        unavail = reconcile_popqa_external(
            "all", "json_raw_3", "popqa_15shot_combined_outside",
            cell_scores, None, status="not_applicable", reason="qwen3-32b only",
        )
        assert unavail["status"] == "not_applicable"
        assert unavail["cell_primary"] == pytest.approx(0.5)
        assert unavail["external_primary"] is None
        assert unavail["oracle_union"] is None
