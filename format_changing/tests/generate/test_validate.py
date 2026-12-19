"""Tests for format_changing.generate.validate: card inputs, cell specs, and row invariants."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import pytest
from shared_core.common.runs import UpstreamError

from format_changing.common.examples import FEWSHOT
from format_changing.common.prompts_matrix import STOP_STRINGS
from format_changing.common.prompts_minyan import MINYAN_STOP
from format_changing.generate.validate import expected_cell_spec, validate_card_inputs, validate_row


def _write_manifest(inputs_dir: Path, rows: list[tuple[str, str, str]]) -> Path:
    inputs_dir.mkdir(parents=True, exist_ok=True)
    p = inputs_dir / "manifest.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "source", "sha256"])
        w.writerows(rows)
    return p


def _base_card(task: str = "paper", cell: str = "nl_chat_0", **settings_extra) -> dict:
    settings = {"task": task, "cell": cell, "model": "qwen3-32b", "max_new_tokens": 6, **settings_extra}
    return {"settings": settings, "inputs": [{"file": "x.jsonl", "sha256": "a" * 64}]}


def _base_row(**overrides) -> dict:
    row = {
        "item_id": "p0",
        "batch_index": 0,
        "cell": "nl_chat_0",
        "task": "paper",
        "suite": "track_b_paper",
        "shot_set": "zero_shot",
        "prompt_tokens": 12,
        "prompt_sha256": "f" * 64,
        "raw_text": "Ann Lee",
        "trimmed_text": "Ann Lee",
        "extracted_answer": "Ann Lee",
        "parse_status": "clean",
        "finish_reason": "stop",
        "stop_kind": "token",
        "stop_token_id": 151645,
        "matched_stop_str": None,
        "token_ids": [10, 11],
        "token_logps": [-0.5, -0.2],
        "n_scored": 2,
        "logp_sum": -0.7,
        "logp_mean": -0.35,
        "stop_logp": -0.1,
    }
    row.update(overrides)
    return row


def test_validate_card_inputs_ok_and_refusals(tmp_path):
    sha_a, sha_b = "a" * 64, "b" * 64
    inputs = tmp_path / "inputs"
    _write_manifest(inputs, [("a.jsonl", "src/a", sha_a), ("b.csv", "src/b", sha_b)])
    card = {
        "inputs": [{"file": "format_changing/data/inputs/a.jsonl", "sha256": sha_a}, {"file": "b.csv", "sha256": sha_b}],
        "settings": {"inputs_sha256": [sha_a, sha_b]},
    }
    validate_card_inputs(card, inputs_dir=inputs)

    with pytest.raises(UpstreamError, match="missing manifest"):
        validate_card_inputs(card, inputs_dir=tmp_path / "nope")
    with pytest.raises(UpstreamError, match="non-empty"):
        validate_card_inputs({"inputs": [], "settings": {}}, inputs_dir=inputs)
    with pytest.raises(UpstreamError, match="not listed"):
        validate_card_inputs({"inputs": [{"file": "c.jsonl", "sha256": sha_a}], "settings": {}}, inputs_dir=inputs)
    with pytest.raises(UpstreamError, match="sha256 mismatch"):
        validate_card_inputs({"inputs": [{"file": "a.jsonl", "sha256": sha_b}], "settings": {}}, inputs_dir=inputs)
    with pytest.raises(UpstreamError, match="inputs_sha256"):
        validate_card_inputs({
            "inputs": [{"file": "a.jsonl", "sha256": sha_a}],
            "settings": {"inputs_sha256": [sha_b]},
        }, inputs_dir=inputs)


def test_expected_cell_spec_all_suites():
    s = expected_cell_spec("paper", "nl_chat_0")
    assert s == {"fmt": "nl", "wrapper": "chat", "shots": 0, "suite": "track_b_paper", "stop_strings": STOP_STRINGS["nl_chat"], "parser_task": "paper"}
    s = expected_cell_spec("paper", "json_raw_3")
    assert s == {"fmt": "json", "wrapper": "raw", "shots": 3, "suite": "track_b_paper", "stop_strings": STOP_STRINGS["json"], "parser_task": "paper"}
    s = expected_cell_spec("paper", "bib3")
    assert s == {"fmt": "bib3", "wrapper": "raw", "shots": 3, "suite": "track_a_paper", "stop_strings": MINYAN_STOP["bib3"], "parser_task": "paper"}
    s = expected_cell_spec("popqa", "md_table_chat_3")
    assert s == {"fmt": "md_table", "wrapper": "chat", "shots": 3, "suite": "track_b_popqa", "stop_strings": STOP_STRINGS["md_table"], "parser_task": "popqa"}
    s = expected_cell_spec("popqa_diag_author", "chat0")
    assert s == {"fmt": "chat0", "wrapper": "chat", "shots": 0, "suite": "minyan_popqa_diag", "stop_strings": MINYAN_STOP["chat0"], "parser_task": "popqa"}
    with pytest.raises(UpstreamError):
        expected_cell_spec("paper", "chat0")
    with pytest.raises(UpstreamError):
        expected_cell_spec("other", "nl_chat_0")


def test_validate_row_valid_variants():
    validate_row(_base_row(), _base_card("paper", "nl_chat_0"))
    # Empty token-stopped answer
    empty = _base_row(
        raw_text="", trimmed_text="", extracted_answer="", parse_status="empty",
        token_ids=[], token_logps=[], n_scored=0, logp_sum=0.0, logp_mean=None, stop_logp=-0.2,
    )
    validate_row(empty, _base_card("paper", "nl_chat_0"))
    # String-stopped bib3 on FEWSHOT paper -> fewshot_alt_bib3x1
    fs_id = FEWSHOT[0]["paper_id"]
    bib_row = _base_row(
        item_id=fs_id, cell="bib3", suite="track_a_paper", shot_set="fewshot_alt_bib3x1",
        raw_text="Lee, Ann},\nextra", trimmed_text="Lee, Ann", extracted_answer="Ann Lee",
        parse_status="clean", finish_reason="stop", stop_kind="string",
        stop_token_id=None, matched_stop_str="},\n", stop_logp=None,
    )
    validate_row(bib_row, _base_card("paper", "bib3"))
    # Length-stopped popqa
    len_row = _base_row(
        task="popqa", cell="kv_raw_3", suite="track_b_popqa", shot_set="popqa_fewshot_3",
        raw_text="Paris", trimmed_text="Paris", extracted_answer="Paris", parse_status="truncated_recovered",
        finish_reason="length", stop_kind="length", stop_token_id=None, matched_stop_str=None, stop_logp=None,
        token_ids=[1, 2, 3, 4, 5, 6], token_logps=[-0.1] * 6, n_scored=6, logp_sum=-0.6, logp_mean=-0.1,
    )
    validate_row(len_row, _base_card("popqa", "kv_raw_3", max_new_tokens=6))
    # PopQA diag fewshot_main
    diag_row = _base_row(
        task="popqa_diag_full", cell="list3", suite="minyan_popqa_diag", shot_set="fewshot_main",
        raw_text="Paris\n", trimmed_text="Paris", extracted_answer="Paris", parse_status="clean",
        finish_reason="stop", stop_kind="string", stop_token_id=None, matched_stop_str="\n", stop_logp=None,
    )
    validate_row(diag_row, _base_card("popqa_diag_full", "list3"))


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"task": "popqa"}, "task"),
        ({"cell": "bib3"}, "cell"),
        ({"suite": "track_a_paper"}, "suite"),
        ({"shot_set": "fewshot_main"}, "shot_set"),
        ({"batch_index": -1}, "batch_index"),
        ({"batch_index": True}, "batch_index"),
        ({"prompt_tokens": 0}, "prompt_tokens"),
        ({"prompt_sha256": "ABCD" * 16}, "prompt_sha256"),
        ({"prompt_sha256": "deadbeef"}, "prompt_sha256"),
        ({"token_ids": [True, 11]}, "token_ids"),
        ({"token_logps": [math.nan, -0.2]}, "token_logps"),
        ({"token_logps": [math.inf, -0.2]}, "token_logps"),
        ({"n_scored": 1}, "n_scored"),
        ({"logp_sum": -1.0}, "logp_sum"),
        ({"logp_mean": -0.9}, "logp_mean"),
        ({"logp_mean": None}, "logp_mean"),
        ({"stop_kind": "other"}, "stop_kind"),
        ({"finish_reason": "length"}, "finish_reason"),
        ({"stop_token_id": None}, "stop_token_id"),
        ({"matched_stop_str": "\n"}, "matched_stop_str"),
        ({"stop_logp": None}, "stop_logp"),
        ({"raw_text": "Ann Lee\n"}, "raw_text"),
        ({"extracted_answer": "Wrong"}, "extracted_answer"),
        ({"parse_status": "empty"}, "parse_status"),
    ],
)
def test_validate_row_refusals(overrides, match):
    with pytest.raises(UpstreamError, match=match):
        validate_row(_base_row(**overrides), _base_card("paper", "nl_chat_0"))


def test_validate_row_string_and_length_refusals():
    # Bad matched_stop_str
    bad_str = _base_row(
        cell="kv_raw_0", suite="track_b_paper", finish_reason="stop", stop_kind="string",
        stop_token_id=None, matched_stop_str="}\n", stop_logp=None, raw_text="Ann Lee}\n",
    )
    with pytest.raises(UpstreamError, match="matched_stop_str"):
        validate_row(bad_str, _base_card("paper", "kv_raw_0"))
    # raw_text doesn't start with trimmed_text + matched_stop_str
    bad_prefix = _base_row(
        cell="kv_raw_0", suite="track_b_paper", finish_reason="stop", stop_kind="string",
        stop_token_id=None, matched_stop_str="\n", stop_logp=None, raw_text="Other\n", trimmed_text="Ann Lee",
    )
    with pytest.raises(UpstreamError, match="startswith"):
        validate_row(bad_prefix, _base_card("paper", "kv_raw_0"))
    # length stop with n_scored != max_new_tokens
    bad_len = _base_row(
        raw_text="Ann Lee", trimmed_text="Ann Lee", extracted_answer="Ann Lee", parse_status="truncated_recovered",
        finish_reason="length", stop_kind="length", stop_token_id=None, matched_stop_str=None, stop_logp=None,
    )
    with pytest.raises(UpstreamError, match="max_new_tokens"):
        validate_row(bad_len, _base_card("paper", "nl_chat_0", max_new_tokens=6))
    # Empty answer with non-null logp_mean
    bad_empty = _base_row(
        raw_text="", trimmed_text="", extracted_answer="", parse_status="empty",
        token_ids=[], token_logps=[], n_scored=0, logp_sum=0.0, logp_mean=0.0, stop_logp=-0.1,
    )
    with pytest.raises(UpstreamError, match="logp_mean"):
        validate_row(bad_empty, _base_card("paper", "nl_chat_0"))
    # Positive log-probability refused
    bad_pos = _base_row(token_logps=[0.1, -0.2], logp_sum=-0.1, logp_mean=-0.05)
    with pytest.raises(UpstreamError, match="<= 0"):
        validate_row(bad_pos, _base_card("paper", "nl_chat_0"))
    bad_pos_stop = _base_row(stop_logp=0.5)
    with pytest.raises(UpstreamError, match="<= 0"):
        validate_row(bad_pos_stop, _base_card("paper", "nl_chat_0"))
    # Skipped earlier valid stop string refused
    skipped_stop = _base_row(
        cell="kv_raw_0", suite="track_b_paper", finish_reason="stop", stop_kind="string",
        stop_token_id=None, matched_stop_str="\n", stop_logp=None,
        raw_text="A\nB\n", trimmed_text="A\nB", extracted_answer="A", parse_status="clean",
    )
    with pytest.raises(UpstreamError, match="earliest valid stop"):
        validate_row(skipped_stop, _base_card("paper", "kv_raw_0"))
    # Unstripped valid stop string inside token-stopped row refused
    unstripped_tok = _base_row(
        cell="kv_raw_0", suite="track_b_paper", finish_reason="stop", stop_kind="token",
        stop_token_id=151645, matched_stop_str=None, stop_logp=-0.1,
        raw_text="A\nB", trimmed_text="A\nB", extracted_answer="A", parse_status="clean",
    )
    with pytest.raises(UpstreamError, match="unstripped valid stop string"):
        validate_row(unstripped_tok, _base_card("paper", "kv_raw_0"))
