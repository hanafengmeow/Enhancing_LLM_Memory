"""CSV schemas, atomic writers, summary aggregators, and cross-model table builders."""

from __future__ import annotations

import csv
import io
import math
from pathlib import Path

from shared_core.common.files import write_text_atomic

from ..common.parsers import PARSE_STATUSES

_PAPER_METRIC_KEYS = (
    "m", "h", "u", "names", "m_strict", "coverage", "recall",
    "precision", "precision_n", "f1", "perfect", "any", "first_author", "no_names",
)
_POPQA_METRIC_KEYS = ("main_correct", "pred_words_mean", "pred_chars_mean", "refusal_rate")
_FINISH_KEYS = ("finish_length", "finish_length_rate")

SUMMARY_COLUMNS: tuple[str, ...] = (
    "suite", "cohort", "cell", "n", *_PAPER_METRIC_KEYS, *_POPQA_METRIC_KEYS, *_FINISH_KEYS,
)
STRATA_COLUMNS: tuple[str, ...] = (
    "suite", "stratum", "cell", "n", *_PAPER_METRIC_KEYS, *_POPQA_METRIC_KEYS, *_FINISH_KEYS,
)
PAPER_TRANSITION_COLUMNS: tuple[str, ...] = (
    "cohort", "cell", "baseline", "n",
    "retained_m", "recovered_m", "lost_m", "net_m", "union_m", "baseline_m", "cell_m",
    "greedy_author_retention", "greedy_author_loss_rate",
    "both_hit", "paper_gained", "paper_lost", "neither_hit", "oracle_union_any_rate",
)
POPQA_TRANSITION_COLUMNS: tuple[str, ...] = (
    "stratum", "cell", "baseline", "n",
    "retained_correct", "recovered_correct", "lost_correct", "both_wrong",
    "net_acc", "greedy_loss_rate", "oracle_union_acc",
)
CONTRAST_COLUMNS: tuple[str, ...] = (
    "cohort", "contrast_id", "contrast_kind", "factor",
    "cell_a", "cell_b", "metric", "n", "mean_a", "mean_b", "diff", "ci_low", "ci_high",
)
PARSE_STATUS_COLUMNS: tuple[str, ...] = (
    "cohort", "cell", "n",
    *tuple(f"{s}_count" for s in PARSE_STATUSES),
    *tuple(f"{s}_share" for s in PARSE_STATUSES),
    "finish_length_count", "finish_length_share", "stop_string_count", "stop_token_count",
)
RECONCILIATION_COLUMNS: tuple[str, ...] = (
    "cohort", "cell", "baseline", "n",
    "m", "h", "u", "recall", "any",
    "m_raw", "h_raw", "u_raw", "recall_raw", "any_raw",
    "baseline_m", "baseline_h", "baseline_u", "baseline_recall", "baseline_any",
    "baseline_m_raw", "baseline_h_raw", "baseline_u_raw", "baseline_recall_raw", "baseline_any_raw",
    "exact_text_match_count", "exact_text_match_rate",
)
EXTERNAL_RECONCILIATION_COLUMNS: tuple[str, ...] = (
    "task", "cohort", "cell", "external_baseline", "status", "reason", "n",
    "cell_primary", "external_primary", "diff_primary",
    "exact_text_match_count", "exact_text_match_rate",
    "retained", "recovered", "lost", "oracle_union",
)
ORACLE_UNION_COLUMNS: tuple[str, ...] = (
    "cohort", "n", "n_cells",
    "union_m_mean", "union_any_rate", "baseline_m_mean", "baseline_any_rate",
    "union_acc", "baseline_acc",
)
CROSS_MODEL_SUMMARY_COLUMNS: tuple[str, ...] = ("model",) + SUMMARY_COLUMNS
CROSS_MODEL_CONTRAST_COLUMNS: tuple[str, ...] = ("model",) + CONTRAST_COLUMNS
CROSS_MODEL_TRANSITION_COLUMNS: tuple[str, ...] = (
    "model", *PAPER_TRANSITION_COLUMNS,
    "stratum", "retained_correct", "recovered_correct", "lost_correct",
    "both_wrong", "net_acc", "greedy_loss_rate", "oracle_union_acc",
)


def _format_cell(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        if math.isinf(value):
            return str(value)
        if value != 0.0 and abs(value) < 1e-8:
            return f"{value:.6g}"
        text = f"{value:.8f}".rstrip("0").rstrip(".")
        return "0" if text in ("", "-0") else text
    return str(value)


def write_csv(path: Path, columns: tuple[str, ...] | list[str], rows: list[dict]) -> Path:
    """Write rows to CSV atomically with exact column order and None/NaN as empty string."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(columns)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n", extrasaction="raise")
    writer.writeheader()
    for row in rows:
        writer.writerow({col: _format_cell(row.get(col)) for col in fieldnames} | {
            k: _format_cell(v) for k, v in row.items() if k not in fieldnames
        })
    write_text_atomic(out_path, buf.getvalue())
    return out_path


def _mean_valid(rows: list[dict], key: str) -> tuple[float | None, int]:
    vals = [float(r[key]) for r in rows if r.get(key) is not None and not math.isnan(float(r[key]))]
    return (sum(vals) / len(vals), len(vals)) if vals else (None, 0)


def summarize_paper_cell(cell: str, suite: str, cohort: str, scores: list[dict]) -> dict:
    """Aggregate paper score_answer rows into a SUMMARY_COLUMNS row."""
    n = len(scores)
    row: dict = {col: None for col in SUMMARY_COLUMNS}
    row.update({"suite": suite, "cohort": cohort, "cell": cell, "n": n})
    for key in ("m", "h", "u", "names", "m_strict", "coverage", "recall", "f1", "perfect", "any", "first_author", "no_names"):
        row[key], _ = _mean_valid(scores, key)
    row["precision"], row["precision_n"] = _mean_valid(scores, "precision")
    finish_len = sum(1 for s in scores if s.get("finish_reason") == "length")
    row["finish_length"] = finish_len
    row["finish_length_rate"] = finish_len / n if n else None
    return row


def _pred_length(score: dict) -> tuple[float, float]:
    words = score.get("pred_words")
    chars = score.get("pred_chars")
    if words is not None and chars is not None:
        return float(words), float(chars)
    text = score.get("pred")
    if text is None:
        text = score.get("extracted_answer") or ""
    return (float(len(text.split())) if words is None else float(words)), (
        float(len(text)) if chars is None else float(chars)
    )


def summarize_popqa_cell(cell: str, suite: str, stratum: str, scores: list[dict]) -> dict:
    """Aggregate PopQA score rows into a STRATA_COLUMNS row."""
    n = len(scores)
    row: dict = {col: None for col in STRATA_COLUMNS}
    row.update({"suite": suite, "stratum": stratum, "cell": cell, "n": n})
    row["main_correct"], _ = _mean_valid(scores, "main_correct")
    if n:
        lengths = [_pred_length(s) for s in scores]
        row["pred_words_mean"] = sum(w for w, _ in lengths) / n
        row["pred_chars_mean"] = sum(c for _, c in lengths) / n
    refusal_key = "is_refusal" if any("is_refusal" in s for s in scores) else "refusal"
    row["refusal_rate"], _ = _mean_valid(scores, refusal_key)
    finish_len = sum(1 for s in scores if s.get("finish_reason") == "length")
    row["finish_length"] = finish_len
    row["finish_length_rate"] = finish_len / n if n else None
    return row


def parse_status_rows(cohort: str, rows_by_cell: dict[str, list[dict]]) -> list[dict]:
    """Count and compute shares for every parse_status plus finish/stop kinds per cell."""
    out: list[dict] = []
    for cell, items in rows_by_cell.items():
        n = len(items)
        counts = {status: 0 for status in PARSE_STATUSES}
        finish_len = stop_str = stop_tok = 0
        for item in items:
            status = item.get("parse_status")
            if status in counts:
                counts[status] += 1
            if item.get("finish_reason") == "length":
                finish_len += 1
            stop_kind = item.get("stop_kind")
            if stop_kind == "string":
                stop_str += 1
            elif stop_kind == "token":
                stop_tok += 1
        row: dict = {"cohort": cohort, "cell": cell, "n": n}
        for status in PARSE_STATUSES:
            row[f"{status}_count"] = counts[status]
            row[f"{status}_share"] = counts[status] / n if n else None
        row["finish_length_count"] = finish_len
        row["finish_length_share"] = finish_len / n if n else None
        row["stop_string_count"] = stop_str
        row["stop_token_count"] = stop_tok
        out.append(row)
    return out


def _raw_recall(item: dict) -> float | None:
    if item.get("recall_raw") is not None:
        return float(item["recall_raw"])
    if item.get("hr2_raw") is not None:
        return 1.0 - float(item["hr2_raw"])
    m_raw, h_raw, u_raw = item.get("m_raw"), item.get("h_raw"), item.get("u_raw")
    if m_raw is None or h_raw is None or u_raw is None:
        return None
    denom = float(m_raw) + float(h_raw) + float(u_raw)
    return float(m_raw) / denom if denom else None


def _raw_any(item: dict) -> float | None:
    if item.get("any_raw") is not None:
        return float(item["any_raw"])
    if item.get("m_raw") is not None:
        return float(int(float(item["m_raw"]) >= 1))
    return None


def _item_text(item: dict) -> str:
    for key in ("extracted_answer", "trimmed_text", "raw_text", "text"):
        if key in item and item[key] is not None:
            return str(item[key])
    raise ValueError("reconciliation item is missing answer text field")


def _side_metrics(items: list[dict], prefix: str) -> dict:
    out: dict = {}
    for key in ("m", "h", "u", "recall", "any", "m_raw", "h_raw", "u_raw"):
        out[f"{prefix}{key}"], _ = _mean_valid(items, key)
    raw_rec = [v for v in (_raw_recall(x) for x in items) if v is not None and not math.isnan(v)]
    raw_any = [v for v in (_raw_any(x) for x in items) if v is not None and not math.isnan(v)]
    out[f"{prefix}recall_raw"] = sum(raw_rec) / len(raw_rec) if raw_rec else None
    out[f"{prefix}any_raw"] = sum(raw_any) / len(raw_any) if raw_any else None
    return out


def reconciliation_row(
    cohort: str,
    cell: str,
    baseline_name: str,
    scores: list[dict],
    baseline_scores: list[dict],
) -> dict:
    """Compare score_answer vs raw DUA metrics and exact text match rate against baseline."""
    matches = 0
    for a, b in zip(scores, baseline_scores, strict=True):
        if _item_text(a) == _item_text(b):
            matches += 1
    n = len(scores)
    row: dict = {"cohort": cohort, "cell": cell, "baseline": baseline_name, "n": n}
    row.update(_side_metrics(scores, ""))
    row.update(_side_metrics(baseline_scores, "baseline_"))
    row["exact_text_match_count"] = matches
    row["exact_text_match_rate"] = matches / n if n else None
    return row


def aggregate_cross_model(model_tables: list[tuple[str, dict[str, list[dict]]]]) -> dict[str, list[dict]]:
    """Combine per-model table dicts into cross-model summary, contrast, and transition lists."""
    summary_rows: list[dict] = []
    contrast_rows: list[dict] = []
    transition_rows: list[dict] = []
    for model, tables in model_tables:
        summary_rows.extend({"model": model, **row} for row in tables.get("summary", ()))
        contrast_rows.extend({"model": model, **row} for row in tables.get("contrasts", ()))
        for key in ("transitions", "paper_transitions", "popqa_transitions"):
            transition_rows.extend({"model": model, **row} for row in tables.get(key, ()))
    return {
        "cross_model_summary": summary_rows,
        "cross_model_contrasts": contrast_rows,
        "cross_model_transitions": transition_rows,
    }
