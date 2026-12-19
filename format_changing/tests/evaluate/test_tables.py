"""Unit tests for format_changing.evaluate.tables."""

from __future__ import annotations

import csv
import math

import pytest

from format_changing.common.parsers import PARSE_STATUSES
from format_changing.evaluate.scoring import score_paper_item
from format_changing.evaluate.tables import (
    CONTRAST_COLUMNS,
    CROSS_MODEL_CONTRAST_COLUMNS,
    CROSS_MODEL_SUMMARY_COLUMNS,
    CROSS_MODEL_TRANSITION_COLUMNS,
    EXTERNAL_RECONCILIATION_COLUMNS,
    ORACLE_UNION_COLUMNS,
    PAPER_TRANSITION_COLUMNS,
    PARSE_STATUS_COLUMNS,
    POPQA_TRANSITION_COLUMNS,
    RECONCILIATION_COLUMNS,
    STRATA_COLUMNS,
    SUMMARY_COLUMNS,
    aggregate_cross_model,
    parse_status_rows,
    reconciliation_row,
    summarize_paper_cell,
    summarize_popqa_cell,
    write_csv,
)


def test_write_csv_atomic_column_order_and_nan_none(tmp_path):
    out = tmp_path / "nested" / "test.csv"
    rows = [
        {"b": 1 / 3, "a": None, "c": math.nan},
        {"a": "hello", "b": 0.0, "c": 2.5},
        {"a": "flag", "b": True, "c": 1e-10},
    ]
    returned = write_csv(out, ("a", "b", "c"), rows)
    assert returned == out
    raw_lines = out.read_text(encoding="utf-8").splitlines()
    assert raw_lines[0] == "a,b,c"
    assert raw_lines[1] == ",0.33333333,"
    assert raw_lines[2] == "hello,0,2.5"
    assert raw_lines[3] == "flag,1,1e-10"
    assert not list(out.parent.glob(".*.tmp"))

    with pytest.raises(ValueError):
        write_csv(out, ("a", "b"), [{"a": 1, "b": 2, "unexpected": 3}])


def test_summarize_paper_and_popqa_cells():
    paper_scores = [
        {
            "m": 1, "h": 1, "u": 2, "names": 2, "m_strict": 1,
            "coverage": 0.25, "recall": 0.25, "precision": 0.5,
            "f1": 0.4, "perfect": 0, "any": 1, "first_author": 1, "no_names": 0,
            "finish_reason": "stop",
        },
        {
            "m": 0, "h": 0, "u": 2, "names": 0, "m_strict": 0,
            "coverage": 0.0, "recall": 0.0, "precision": None,
            "f1": 0.0, "perfect": 0, "any": 0, "first_author": 0, "no_names": 1,
            "finish_reason": "length",
        },
    ]
    p_row = summarize_paper_cell("bib3", "track_a", "all_9108", paper_scores)
    assert set(p_row) == set(SUMMARY_COLUMNS)
    assert p_row["n"] == 2
    assert p_row["m"] == pytest.approx(0.5)
    assert p_row["precision"] == pytest.approx(0.5)
    assert p_row["precision_n"] == 1
    assert p_row["finish_length"] == 1
    assert p_row["finish_length_rate"] == pytest.approx(0.5)
    assert p_row["main_correct"] is None

    popqa_scores = [
        {"main_correct": 1, "extracted_answer": "Herman Melville", "is_refusal": 0, "finish_reason": "stop"},
        {"main_correct": 0, "pred": "unknown", "is_refusal": 1, "finish_reason": "length"},
    ]
    q_row = summarize_popqa_cell("json_raw_3", "track_b", "author", popqa_scores)
    assert set(q_row) == set(STRATA_COLUMNS)
    assert q_row["n"] == 2
    assert q_row["main_correct"] == pytest.approx(0.5)
    assert q_row["pred_words_mean"] == pytest.approx(1.5)
    assert q_row["pred_chars_mean"] == pytest.approx((15 + 7) / 2)
    assert q_row["refusal_rate"] == pytest.approx(0.5)
    assert q_row["finish_length"] == 1
    assert q_row["recall"] is None


def test_parse_status_rows_counts_and_shares():
    rows_by_cell = {
        "json_raw_3": [
            {"parse_status": "clean", "finish_reason": "stop", "stop_kind": "string"},
            {"parse_status": "unclosed_eos", "finish_reason": "stop", "stop_kind": "token"},
            {"parse_status": "truncated_recovered", "finish_reason": "length", "stop_kind": "length"},
            {"parse_status": "placeholder", "finish_reason": "length", "stop_kind": "length"},
        ]
    }
    res = parse_status_rows("all_9108", rows_by_cell)
    assert len(res) == 1
    row = res[0]
    assert set(row) == set(PARSE_STATUS_COLUMNS)
    for status in PARSE_STATUSES:
        expected = 1 if status in ("clean", "unclosed_eos", "truncated_recovered", "placeholder") else 0
        assert row[f"{status}_count"] == expected
        assert row[f"{status}_share"] == pytest.approx(expected / 4)
    assert row["finish_length_count"] == 2
    assert row["finish_length_share"] == pytest.approx(0.5)
    assert row["stop_string_count"] == 1
    assert row["stop_token_count"] == 1


def test_reconciliation_row_side_by_side_and_exact_match():
    cell = [
        {"m": 1, "h": 1, "u": 0, "recall": 0.5, "any": 1, "m_raw": 1, "h_raw": 2, "u_raw": 0, "hr2_raw": 0.5, "trimmed_text": "A; B"},
        {"m": 0, "h": 1, "u": 1, "recall": 0.0, "any": 0, "m_raw": 0, "h_raw": 1, "u_raw": 1, "hr2_raw": 1.0, "trimmed_text": "C"},
    ]
    base = [
        {"m": 1, "h": 0, "u": 1, "recall": 0.5, "any": 1, "m_raw": 1, "h_raw": 1, "u_raw": 1, "hr2_raw": 0.6, "trimmed_text": "A; B"},
        {"m": 0, "h": 2, "u": 1, "recall": 0.0, "any": 0, "m_raw": 0, "h_raw": 2, "u_raw": 1, "hr2_raw": 1.0, "trimmed_text": "D"},
    ]
    row = reconciliation_row("all_9108", "chat0", "step1_greedy", cell, base)
    assert set(row) == set(RECONCILIATION_COLUMNS)
    assert row["h"] == pytest.approx(1.0)
    assert row["h_raw"] == pytest.approx(1.5)
    assert row["recall_raw"] == pytest.approx(0.25)
    assert row["any_raw"] == pytest.approx(0.5)
    assert row["baseline_recall_raw"] == pytest.approx(0.2)
    assert row["exact_text_match_count"] == 1
    assert row["exact_text_match_rate"] == pytest.approx(0.5)


def test_reconciliation_row_uses_extracted_answer_and_rejects_missing_text():
    a = score_paper_item(["Ada Lovelace"], "Ada Lovelace", "stop")
    b = score_paper_item(["Ada Lovelace"], "Grace Hopper", "stop")
    diff = reconciliation_row("all_9108", "bib3", "nl_chat_0", [a], [b])
    assert diff["exact_text_match_count"] == 0
    assert diff["exact_text_match_rate"] == pytest.approx(0.0)

    c = score_paper_item(["Ada Lovelace"], "Ada Lovelace", "stop")
    same = reconciliation_row("all_9108", "bib3", "nl_chat_0", [a], [c])
    assert same["exact_text_match_count"] == 1
    assert same["exact_text_match_rate"] == pytest.approx(1.0)

    # extracted_answer takes precedence over trimmed_text / raw_text / text
    pref_a = {**a, "extracted_answer": "Ada Lovelace", "trimmed_text": "SAME"}
    pref_b = {**b, "extracted_answer": "Grace Hopper", "trimmed_text": "SAME"}
    pref = reconciliation_row("all_9108", "bib3", "nl_chat_0", [pref_a], [pref_b])
    assert pref["exact_text_match_count"] == 0

    # Actual empty string is valid and matches ""
    empty_a = {"m": 0, "h": 0, "u": 1, "recall": 0.0, "any": 0, "extracted_answer": ""}
    empty_b = {"m": 0, "h": 0, "u": 1, "recall": 0.0, "any": 0, "extracted_answer": ""}
    empty_row = reconciliation_row("all_9108", "bib3", "nl_chat_0", [empty_a], [empty_b])
    assert empty_row["exact_text_match_count"] == 1
    assert empty_row["exact_text_match_rate"] == pytest.approx(1.0)

    # Missing or all-None text fields must raise ValueError
    missing = {"m": 0, "h": 0, "u": 1, "recall": 0.0, "any": 0}
    with pytest.raises(ValueError, match="missing answer text field"):
        reconciliation_row("all_9108", "bib3", "nl_chat_0", [missing], [a])
    all_none = {"m": 0, "h": 0, "u": 1, "recall": 0.0, "any": 0, "extracted_answer": None, "text": None}
    with pytest.raises(ValueError, match="missing answer text field"):
        reconciliation_row("all_9108", "bib3", "nl_chat_0", [a], [all_none])


def test_aggregate_cross_model_and_exported_column_lists(tmp_path):
    t1 = {
        "summary": [{"suite": "track_b", "cohort": "all", "cell": "json_raw_3", "n": 10}],
        "contrasts": [{"cohort": "all", "contrast_id": "json_raw_3_minus_nl_chat_0", "diff": 0.1}],
        "transitions": [{"cohort": "all", "cell": "json_raw_3", "baseline": "nl_chat_0", "n": 10}],
    }
    t2 = {
        "summary": [{"suite": "track_b", "cohort": "all", "cell": "kv_raw_3", "n": 10}],
        "contrasts": [],
        "popqa_transitions": [{"stratum": "all", "cell": "kv_raw_3", "baseline": "nl_chat_0", "n": 10}],
    }
    agg = aggregate_cross_model([("qwen3-32b", t1), ("llama-3.1-8b", t2)])
    assert [r["model"] for r in agg["cross_model_summary"]] == ["qwen3-32b", "llama-3.1-8b"]
    assert [r["model"] for r in agg["cross_model_contrasts"]] == ["qwen3-32b"]
    assert [r["model"] for r in agg["cross_model_transitions"]] == ["qwen3-32b", "llama-3.1-8b"]

    for name, cols, rows in (
        ("summary.csv", CROSS_MODEL_SUMMARY_COLUMNS, agg["cross_model_summary"]),
        ("contrasts.csv", CROSS_MODEL_CONTRAST_COLUMNS, agg["cross_model_contrasts"]),
        ("transitions.csv", CROSS_MODEL_TRANSITION_COLUMNS, agg["cross_model_transitions"]),
    ):
        p = write_csv(tmp_path / name, cols, rows)
        with open(p, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            assert tuple(reader.fieldnames or ()) == cols

    for cols in (
        SUMMARY_COLUMNS, STRATA_COLUMNS, PAPER_TRANSITION_COLUMNS, POPQA_TRANSITION_COLUMNS,
        CONTRAST_COLUMNS, PARSE_STATUS_COLUMNS, RECONCILIATION_COLUMNS,
        EXTERNAL_RECONCILIATION_COLUMNS, ORACLE_UNION_COLUMNS,
    ):
        assert len(cols) == len(set(cols))

    assert EXTERNAL_RECONCILIATION_COLUMNS == (
        "task", "cohort", "cell", "external_baseline", "status", "reason", "n",
        "cell_primary", "external_primary", "diff_primary",
        "exact_text_match_count", "exact_text_match_rate",
        "retained", "recovered", "lost", "oracle_union",
    )
