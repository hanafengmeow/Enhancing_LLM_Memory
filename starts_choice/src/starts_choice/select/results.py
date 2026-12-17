"""What a select run writes and how it is read back: the file, every column with its meaning, the writer, the loader
and the run's README.

    data/runs/select/<date>_<model>_<source>-<tag>/predictions.jsonl    one row per paper of the input files

<source> is the recognize run's tag (binary-k8-v1) or frequency-k<K> (the same-pool frequency control). The fitted
taus are in run.json (``calibration``); nothing upstream reads them back.
"""

from __future__ import annotations

import json
from pathlib import Path

from shared_core.common.files import iter_jsonl_resume, write_text_atomic
from shared_core.common.runs import COMPLETE, UpstreamError, read_run_card, resolve_run, run_ref

STEP = "select"
PREDICTIONS_FILE = "predictions.jsonl"
FREQUENCY = "frequency"                     # settings.method of the same-pool frequency control
PREDICTION_COLUMNS = {
    "paper_id": "the paper",
    "part": "its part of split v3 (build, tune, test)",
    "block_id": "its author block (the unit the tune folds keep whole)",
    "fold": "tune: the fold it was held out in (its tau was fitted on the other folds); build and test: null",
    "tau": "the threshold applied: tune, its fold's out-of-fold tau; build and test, the tau refitted on all of tune and "
           "frozen; null: select nobody",
    "n_options": "the options of its pool (people run; 0: a confirmed empty pool)",
    "selected": "the option numbers with score >= tau (scheme B: and at least one vote), ascending",
    "names": "the selected spellings as the pool shows them, in the same order",
    "text": "the answer: the names joined by '; ' (the empty answer when nothing is selected)",
    "changed": "the names the core's reader reads with another text: [{paper_id, candidate, raw, read}] (a final "
               "apostrophe on the last name, a reversed 'Surname, Given'); recorded, never refused",
}


def write_predictions(run_dir: Path, rows: list[dict]) -> None:
    """Write the rows with their columns in PREDICTION_COLUMNS's order; a row with other columns, or no row, is refused."""
    if not rows:
        raise ValueError(f"{PREDICTIONS_FILE}: no rows")
    for r in rows:
        if set(r) != set(PREDICTION_COLUMNS):
            raise ValueError(f"{PREDICTIONS_FILE}: a row has the columns {sorted(set(r) ^ set(PREDICTION_COLUMNS))} too many or too few")
    text = "".join(json.dumps({k: r[k] for k in PREDICTION_COLUMNS}, ensure_ascii=False) + "\n" for r in rows)
    write_text_atomic(run_dir / PREDICTIONS_FILE, text)


def complete_run_dir(ref: str | Path) -> Path:
    """The folder of a complete select run; UpstreamError for a run of another step, a missing or incomplete run."""
    d = resolve_run(ref)
    if not run_ref(d).startswith(f"{STEP}/"):
        raise UpstreamError(f"{ref}: not a run of the {STEP} step (its runs are {STEP}/<run id>)")
    card = read_run_card(d)
    if not card or card.get("status") != COMPLETE:
        raise UpstreamError(f"{ref}: no complete {STEP} run there (run.json status {card.get('status') if card else None!r})")
    return d


def load_predictions(ref: str | Path) -> dict:
    """``{"card", "predictions": {paper: its row without paper_id}}`` in the file's order. Refused (UpstreamError): a
    paper twice; another number of rows than run.json recorded (``written.papers``)."""
    d = complete_run_dir(ref)
    card = read_run_card(d)
    out: dict[str, dict] = {}
    for r in iter_jsonl_resume(d / PREDICTIONS_FILE):
        if r["paper_id"] in out:
            raise UpstreamError(f"{run_ref(d)}: paper {r['paper_id']} has two rows in {PREDICTIONS_FILE}")
        out[r["paper_id"]] = {k: v for k, v in r.items() if k != "paper_id"}
    recorded = (card.get("written") or {}).get("papers")
    if len(out) != recorded:
        raise UpstreamError(f"{run_ref(d)}: {len(out)} rows in {PREDICTIONS_FILE}, run.json recorded {recorded}")
    return {"card": card, "predictions": out}


def run_readme(card: dict) -> str:
    """A run's README.md: what it is, its settings and calibration, the file with every column."""
    s, c = card.get("settings") or {}, card.get("calibration") or {}
    return "\n".join([
        f"# {card.get('run_id')}", "",
        "starts_choice, the select step (CPU): every pool spelling whose recognition score is >= tau is the answer. tau "
        "maximises the true names named subject to no more made-up names than the greedy answer, fitted on the tune part "
        "only (out of fold over author blocks, then refitted on all of tune and frozen for build and test).", "",
        f"- status: {card.get('status')}; model: {s.get('model')}; method: {s.get('method')}; K: {s.get('k')}",
        f"- scores: {s.get('score_runs') or 'the frequency control (candidates / K)'}; pool: {s.get('pool_run')}",
        f"- greedy answer (the budget): {s.get('greedy_source')}",
        f"- folds: {s.get('folds')} (seed {s.get('fold_seed')}); tau frozen: {c.get('tau')}; per fold: "
        f"{[f.get('tau') for f in c.get('folds', [])]}",
        f"- pools whose joined spellings read as another number of names than options (recorded, not refused): "
        f"{(card.get('pool_reading') or {}).get('differ')}",
        f"- written: {card.get('written')}",
        f"- experiment file: {(card.get('experiment') or {}).get('file')}; code commit: {card.get('git_commit')}", "",
        "## Columns", "", f"`{PREDICTIONS_FILE}`, one row per paper:", "", "| Column | Meaning |", "|---|---|",
        *(f"| `{k}` | {v} |" for k, v in PREDICTION_COLUMNS.items()), "",
    ])
