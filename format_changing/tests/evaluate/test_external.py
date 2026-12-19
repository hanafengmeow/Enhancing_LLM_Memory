"""Unit tests for format_changing.evaluate.external (verified data/inputs loaders)."""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import pytest

from shared_core.common.files import sha256_file
from shared_core.common.runs import UpstreamError

from format_changing.common.inputs import MANIFEST, load_popqa, popqa_texts
from format_changing.evaluate.external import (
    POPQA_COMBINED_OUTSIDE_FILE,
    POPQA_PROMPT_FILE,
    POPQA_PROMPT_SHA256,
    load_popqa_combined_outside_greedy,
    load_starts_choice_greedy,
    reconcile_paper_external,
    reconcile_popqa_external,
    starts_choice_baseline_filename,
)
from format_changing.evaluate.scoring import score_paper_item, score_popqa_item
from format_changing.evaluate.tables import EXTERNAL_RECONCILIATION_COLUMNS

_REV = "9216db5781bf21249d130ec9da846c4624c16137"
_CHAT = "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8"


def _write_verified_gz(inputs_dir: Path, filename: str, rows: list[dict], *, register: bool = True) -> Path:
    inputs_dir.mkdir(parents=True, exist_ok=True)
    target = inputs_dir / filename
    with gzip.open(target, "wt", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    if register:
        _register_manifest(inputs_dir, filename, sha256_file(target))
    return target


def _register_manifest(inputs_dir: Path, filename: str, digest: str, source: str = "test-source") -> None:
    manifest = inputs_dir / MANIFEST
    existing: list[dict] = []
    if manifest.is_file():
        with open(manifest, encoding="utf-8", newline="") as fh:
            existing = [r for r in csv.DictReader(fh) if r["file"] != filename]
    existing.append({"file": filename, "source": source, "sha256": digest})
    with open(manifest, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["file", "source", "sha256"])
        writer.writeheader()
        writer.writerows(existing)


def _popqa_row(tid: str = "popqa:1", text: str = "Ada", **overrides) -> dict:
    row = {
        "text_id": tid, "text": text, "finish_reason": "stop", "model": "qwen3-32b",
        "prompt_file": POPQA_PROMPT_FILE, "prompt_sha256": POPQA_PROMPT_SHA256,
        "model_revision": _REV, "chat_template_sha256": _CHAT,
        "git_commit": "5f575bfab18b852a25f48e5fd6382d78a63205a2",
        "shard": 1, "source_run": "popqa/data/runs/greedy/2026-12-09_qwen3-32b_greedy-all.shard1of4",
    }
    row.update(overrides)
    return row


def _starts_row(pid: str = "p1", text: str = "Ada Lovelace", **overrides) -> dict:
    row = {
        "paper_id": pid, "text": text, "finish_reason": "stop", "model": "qwen3-32b",
        "model_revision": _REV, "chat_template_sha256": _CHAT,
    }
    row.update(overrides)
    return row


class TestPopQACombinedOutsideLoader:
    def test_not_applicable_for_non_qwen3_32b(self, tmp_path):
        res = load_popqa_combined_outside_greedy(tmp_path, "llama-3.1-8b", ["popqa:1"])
        assert res["baseline"] == "popqa_15shot_combined_outside"
        assert res["status"] == "not_applicable"
        assert res["runs"] == []
        assert res["rows"] is None
        assert "qwen3-32b" in res["reason"]

    def test_real_verified_baseline_exact_3180_main_text(self, real_inputs):
        popqa_rows = load_popqa(real_inputs)
        texts = popqa_texts(popqa_rows)
        tids = [t["text_id"] for t in texts]
        res = load_popqa_combined_outside_greedy(
            real_inputs, "qwen3-32b", tids,
            expected_model_revision=_REV, expected_chat_template_sha256=_CHAT,
        )
        assert res["baseline"] == "popqa_15shot_combined_outside"
        assert res["status"] == "available"
        assert res["input_file"] == POPQA_COMBINED_OUTSIDE_FILE
        assert len(res["input_sha256"]) == 64
        assert len(res["runs"]) == 4
        assert len(res["rows"]) == 13_068
        tid_of_qid = {qid: t["text_id"] for t in texts for qid in t["qids"]}
        hits = sum(score_popqa_item(r, res["rows"][tid_of_qid[r["qid"]]])["main_correct"] for r in popqa_rows)
        assert hits == 3_180

    def test_missing_file_or_manifest_raises(self, tmp_path):
        with pytest.raises(UpstreamError):
            load_popqa_combined_outside_greedy(tmp_path, "qwen3-32b", ["popqa:1"])
        _write_verified_gz(tmp_path, POPQA_COMBINED_OUTSIDE_FILE, [_popqa_row()], register=False)
        with pytest.raises(UpstreamError):
            load_popqa_combined_outside_greedy(tmp_path, "qwen3-32b", ["popqa:1"])

    def test_sha_mismatch_and_corrupt_gz_or_json_raise(self, tmp_path):
        _write_verified_gz(tmp_path, POPQA_COMBINED_OUTSIDE_FILE, [_popqa_row()])
        _register_manifest(tmp_path, POPQA_COMBINED_OUTSIDE_FILE, "0" * 64)
        with pytest.raises(UpstreamError, match="sha256"):
            load_popqa_combined_outside_greedy(tmp_path, "qwen3-32b", ["popqa:1"])

        bad_gz = tmp_path / POPQA_COMBINED_OUTSIDE_FILE
        bad_gz.write_bytes(b"not-a-gzip")
        _register_manifest(tmp_path, POPQA_COMBINED_OUTSIDE_FILE, sha256_file(bad_gz))
        with pytest.raises(UpstreamError):
            load_popqa_combined_outside_greedy(tmp_path, "qwen3-32b", ["popqa:1"])

        with gzip.open(bad_gz, "wt", encoding="utf-8") as fh:
            fh.write("{broken json\n")
        _register_manifest(tmp_path, POPQA_COMBINED_OUTSIDE_FILE, sha256_file(bad_gz))
        with pytest.raises(UpstreamError):
            load_popqa_combined_outside_greedy(tmp_path, "qwen3-32b", ["popqa:1"])

        # Truncated gzip stream (EOFError / zlib.error) must raise UpstreamError
        good_gz = _write_verified_gz(tmp_path, POPQA_COMBINED_OUTSIDE_FILE, [_popqa_row()])
        bad_gz.write_bytes(good_gz.read_bytes()[:-10])
        _register_manifest(tmp_path, POPQA_COMBINED_OUTSIDE_FILE, sha256_file(bad_gz))
        with pytest.raises(UpstreamError):
            load_popqa_combined_outside_greedy(tmp_path, "qwen3-32b", ["popqa:1"])

    def test_stray_plain_jsonl_cannot_hijack_verified_gz(self, tmp_path):
        _write_verified_gz(tmp_path, POPQA_COMBINED_OUTSIDE_FILE, [_popqa_row("popqa:1", "Verified")])
        stray = tmp_path / POPQA_COMBINED_OUTSIDE_FILE.removesuffix(".gz")
        stray.write_text(json.dumps(_popqa_row("popqa:1", "Hijacked")) + "\n", encoding="utf-8")
        res = load_popqa_combined_outside_greedy(tmp_path, "qwen3-32b", ["popqa:1"])
        assert res["rows"] == {"popqa:1": "Verified"}

    @pytest.mark.parametrize(
        ("rows", "kwargs", "pattern"),
        [
            ([_popqa_row(model="llama-3.1-8b")], {}, "model"),
            ([_popqa_row(prompt_file="other.json")], {}, "prompt_file"),
            ([_popqa_row(prompt_sha256="0" * 64)], {}, "prompt_sha256"),
            ([_popqa_row(tid="entityqa:1")], {}, "popqa:"),
            ([_popqa_row(tid="popqa:1"), _popqa_row(tid="popqa:1")], {}, "duplicate"),
            ([_popqa_row(tid="popqa:1"), _popqa_row(tid="popqa:2", model_revision="rev2")], {}, "model_revision"),
            ([_popqa_row(tid="popqa:1"), _popqa_row(tid="popqa:2", chat_template_sha256="chat2")], {}, "chat_template"),
            ([_popqa_row()], {"expected_model_revision": "other-rev"}, "model_revision"),
            ([_popqa_row()], {"expected_chat_template_sha256": "other-chat"}, "chat_template"),
            ([_popqa_row(tid="popqa:1")], {"expected_ids": ["popqa:1", "popqa:2"]}, "missing"),
            ([_popqa_row(finish_reason="error")], {}, "finish_reason"),
            ([], {}, "empty"),
        ],
    )
    def test_schema_version_and_coverage_errors_raise(self, tmp_path, rows, kwargs, pattern):
        _write_verified_gz(tmp_path, POPQA_COMBINED_OUTSIDE_FILE, rows)
        expected_ids = kwargs.pop("expected_ids", ["popqa:1"])
        with pytest.raises(UpstreamError, match=pattern):
            load_popqa_combined_outside_greedy(tmp_path, "qwen3-32b", expected_ids, **kwargs)


class TestStartsChoiceGreedyLoader:
    def test_unavailable_when_absent_from_inputs_and_manifest(self, tmp_path):
        res = load_starts_choice_greedy(tmp_path, "qwen3-32b", ["p1"])
        assert res["baseline"] == "starts_choice_greedy"
        assert res["status"] == "unavailable"
        assert res["rows"] is None
        assert res["runs"] == []

    def test_available_when_verified_in_inputs(self, tmp_path):
        fname = starts_choice_baseline_filename("qwen3-32b")
        _write_verified_gz(tmp_path, fname, [
            _starts_row("p1", "Ada Lovelace", finish_reason="stop"),
            _starts_row("p2", "Grace Hopper", finish_reason="length"),
        ])
        res = load_starts_choice_greedy(
            tmp_path, "qwen3-32b", ["p1", "p2"],
            expected_model_revision=_REV, expected_chat_template_sha256=_CHAT,
        )
        assert res["baseline"] == "starts_choice_greedy"
        assert res["status"] == "available"
        assert res["input_file"] == fname
        assert len(res["input_sha256"]) == 64
        assert res["rows"] == {
            "p1": {"text": "Ada Lovelace", "finish_reason": "stop"},
            "p2": {"text": "Grace Hopper", "finish_reason": "length"},
        }

    def test_unregistered_or_listed_but_missing_raises(self, tmp_path):
        fname = starts_choice_baseline_filename("qwen3-32b")
        _write_verified_gz(tmp_path, fname, [_starts_row()], register=False)
        with pytest.raises(UpstreamError):
            load_starts_choice_greedy(tmp_path, "qwen3-32b", ["p1"])

        (tmp_path / fname).unlink()
        _register_manifest(tmp_path, fname, "a" * 64)
        with pytest.raises(UpstreamError):
            load_starts_choice_greedy(tmp_path, "qwen3-32b", ["p1"])

    @pytest.mark.parametrize(
        ("rows", "kwargs", "pattern"),
        [
            ([_starts_row(model="llama-3.1-8b")], {}, "model"),
            ([_starts_row("p1"), _starts_row("p2", model_revision="rev2")], {}, "model_revision"),
            ([_starts_row("p1")], {"expected_model_revision": "other-rev"}, "model_revision"),
            ([_starts_row("p1")], {"expected_chat_template_sha256": "other-chat"}, "chat_template"),
            ([_starts_row("p1"), _starts_row("p1")], {}, "duplicate"),
            ([_starts_row("p1")], {"expected_ids": ["p1", "p2"]}, "missing"),
        ],
    )
    def test_present_but_invalid_raises(self, tmp_path, rows, kwargs, pattern):
        fname = starts_choice_baseline_filename("qwen3-32b")
        _write_verified_gz(tmp_path, fname, rows)
        expected_ids = kwargs.pop("expected_ids", ["p1"])
        with pytest.raises(UpstreamError, match=pattern):
            load_starts_choice_greedy(tmp_path, "qwen3-32b", expected_ids, **kwargs)

    def test_sha_mismatch_and_broken_symlink_raise(self, tmp_path):
        fname = starts_choice_baseline_filename("qwen3-32b")
        _write_verified_gz(tmp_path, fname, [_starts_row()])
        _register_manifest(tmp_path, fname, "f" * 64)
        with pytest.raises(UpstreamError, match="sha256"):
            load_starts_choice_greedy(tmp_path, "qwen3-32b", ["p1"])
        sym_dir = tmp_path / "sym"
        sym_dir.mkdir()
        (sym_dir / fname).symlink_to(tmp_path / "does_not_exist.gz")
        with pytest.raises(UpstreamError):
            load_starts_choice_greedy(sym_dir, "qwen3-32b", ["p1"])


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
            status="unavailable", reason="optional baseline absent",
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
