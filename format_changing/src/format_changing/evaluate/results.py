"""What a format_changing evaluate run writes and how it is read back."""

from __future__ import annotations

import csv
from pathlib import Path

from shared_core.common.provenance import code_changes_lines
from shared_core.common.runs import COMPLETE, UpstreamError, read_run_card, resolve_run, run_ref

from .tables import (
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
)

STEP = "evaluate"

SUMMARY_FILE = "summary.csv"
STRATA_FILE = "strata.csv"
TRANSITIONS_FILE = "transitions.csv"
CONTRASTS_FILE = "contrasts.csv"
PARSE_STATUS_FILE = "parse_status.csv"
RECONCILIATION_FILE = "reconciliation.csv"
EXTERNAL_RECONCILIATION_FILE = "external_reconciliation.csv"
ORACLE_UNION_FILE = "oracle_union.csv"
POPQA_DIAG_BIBTEX_FILE = "popqa_diag_bibtex.csv"

CROSS_MODEL_SUMMARY_FILE = "cross_model_summary.csv"
CROSS_MODEL_CONTRAST_FILE = "cross_model_contrasts.csv"
CROSS_MODEL_TRANSITION_FILE = "cross_model_transitions.csv"

POPQA_DIAG_BIBTEX_COLUMNS: tuple[str, ...] = (
    "stratum", "cell", "n",
    "extracted_correct", "parsed_bibtex_correct", "raw_bibtex_correct",
    "refusal_rate", "short_alias_excluded_correct", "question_echo_correct",
)

WRITTEN_COLUMNS = {
    SUMMARY_FILE: SUMMARY_COLUMNS,
    STRATA_FILE: STRATA_COLUMNS,
    TRANSITIONS_FILE: tuple(dict.fromkeys((*PAPER_TRANSITION_COLUMNS, *POPQA_TRANSITION_COLUMNS))),
    CONTRASTS_FILE: CONTRAST_COLUMNS,
    PARSE_STATUS_FILE: PARSE_STATUS_COLUMNS,
    RECONCILIATION_FILE: RECONCILIATION_COLUMNS,
    EXTERNAL_RECONCILIATION_FILE: EXTERNAL_RECONCILIATION_COLUMNS,
    ORACLE_UNION_FILE: ORACLE_UNION_COLUMNS,
    POPQA_DIAG_BIBTEX_FILE: POPQA_DIAG_BIBTEX_COLUMNS,
    CROSS_MODEL_SUMMARY_FILE: CROSS_MODEL_SUMMARY_COLUMNS,
    CROSS_MODEL_CONTRAST_FILE: CROSS_MODEL_CONTRAST_COLUMNS,
    CROSS_MODEL_TRANSITION_FILE: CROSS_MODEL_TRANSITION_COLUMNS,
}


def complete_run_dir(ref: str | Path) -> Path:
    """Return directory of a complete evaluate run."""
    d = resolve_run(ref)
    if not run_ref(d).startswith(f"{STEP}/"):
        raise UpstreamError(f"{ref}: not a run of the {STEP} step (expected {STEP}/<run_id>)")
    card = read_run_card(d)
    if not card or card.get("status") != COMPLETE:
        raise UpstreamError(
            f"{ref}: no complete {STEP} run there (status {card.get('status') if card else None!r})"
        )
    return d


def load_table(run_dir: str | Path, filename: str) -> list[dict]:
    """Read one CSV table from a complete evaluate run directory."""
    d = complete_run_dir(run_dir)
    f = d / filename
    if not f.is_file():
        return []
    with open(f, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_evaluate_run(ref: str | Path) -> dict:
    """Load an evaluate run card and all existing CSV tables."""
    d = complete_run_dir(ref)
    card = read_run_card(d)
    tables: dict[str, list[dict]] = {}
    for name in WRITTEN_COLUMNS:
        if (d / name).is_file():
            tables[name.removesuffix(".csv")] = load_table(d, name)
    return {"card": card, "tables": tables, "dir": d}


def run_readme(card: dict) -> str:
    """Render README.md for one completed evaluate run."""
    s = card.get("settings") or {}
    tables = card.get("written_tables") or []
    return "\n".join([
        f"# {card.get('run_id')}", "",
        "format_changing evaluate step (`format_changing/src/format_changing/evaluate/README.md`): "
        "CPU-only scoring, Greedy transitions, contrasts, stratification, and block-bootstrap CIs.", "",
        f"- status: {card.get('status')}; task: {s.get('task')}; model: {s.get('model')}",
        f"- generate_tag: {s.get('generate_tag')}; shards: {s.get('shards')}; expected_limit: {s.get('expected_limit')}",
        f"- n_boot: {s.get('n_boot')}; seed: {s.get('seed')}; ci_level: {s.get('ci_level')}",
        f"- upstream_runs: {len(card.get('upstream_runs', []))}",
        f"- written_tables: {', '.join(tables)}",
        f"- experiment file: {(card.get('experiment') or {}).get('file')}; code commit: {card.get('git_commit')}", "",
        "## Tables", "",
        *(f"- `{t}`" for t in tables), "",
        *code_changes_lines(card),
    ])
