"""What a steer run (Step 3; plan v3 steps 5-8) leaves for the later stages: its modes, file names, columns,
the baseline setting id (owned here and nowhere else) and the loaders.

A run has one mode: ``score`` (the fast score: candidate log p under every setting, scores.jsonl),
``first_name`` (the first name generated, first_names.jsonl) or ``answers`` (full answers with the metric
panel, answers.jsonl). grid.json lists every setting of the run (settings.py), summary_<mode>.csv the
effects per setting and kept_settings.json what the run's keep rule kept for the next run.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ...authorship.metrics.panel import PANEL_KEYS
from ...common.files import read_jsonl
from ...common.runs import resolve_run

STAGE = "steer"
BASELINE = "baseline"                 # the setting_id of the unsteered condition, run inside every job

MODES = ("score", "first_name", "answers")
SCORE, FIRST_NAME, ANSWERS = MODES

GRID_FILE = "grid.json"
SCORES_FILE = "scores.jsonl"
FIRST_NAMES_FILE = "first_names.jsonl"
ANSWERS_FILE = "answers.jsonl"
KEPT_FILE = "kept_settings.json"
ROW_FILES = {SCORE: SCORES_FILE, FIRST_NAME: FIRST_NAMES_FILE, ANSWERS: ANSWERS_FILE}

SETTING_KEYS = ("setting_id", "kind", "method", "aggregation", "seed", "layer", "alpha", "position", "sign")
SCORE_KEYS = ("paper_id", "setting_id", "logp_true_per_position", "margin_pos1", "margin_all", "margin_any_first",
              "own_margin", "candidate_logp", "author_first_logp", "own_logp", "n_fallback", "batch_id")
ANSWER_KEYS = ("paper_id", "setting_id", "generated_text", "finish_reason", "n_tokens", *PANEL_KEYS, "batch_id")
FIRST_NAME_KEYS = ("paper_id", "setting_id", "first_name", "fa1", "any_true_first", "batch_id")
SUMMARY_COLUMNS = (*SETTING_KEYS, "metric", "n", "mean", "effect", "z_cell", "z_pooled", "rank_in_cell",
                   "n_controls_in_cell", "beats_all_controls", "bar", "above_bar")


def summary_file(mode: str) -> str:
    return f"summary_{mode}.csv"


# Every column this stage writes, per file (checked against README.md by tests/test_architecture.py).
WRITTEN_COLUMNS = {GRID_FILE: SETTING_KEYS, SCORES_FILE: SCORE_KEYS, FIRST_NAMES_FILE: FIRST_NAME_KEYS,
                   ANSWERS_FILE: ANSWER_KEYS, summary_file("<mode>"): SUMMARY_COLUMNS}


def load_grid(run: str | Path) -> list[dict]:
    """grid.json: every setting of the run as a dict (SETTING_KEYS), the baseline included."""
    return json.loads((resolve_run(run) / GRID_FILE).read_text(encoding="utf-8"))


def load_rows(run: str | Path, mode: str) -> pd.DataFrame:
    """The rows file of a mode as a table (one row per paper and setting); empty when nothing was written."""
    rows = read_jsonl(resolve_run(run) / ROW_FILES[mode])
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def load_scores(run: str | Path) -> pd.DataFrame:
    return load_rows(run, SCORE)


def load_answers(run: str | Path) -> pd.DataFrame:
    return load_rows(run, ANSWERS)


def load_first_names(run: str | Path) -> pd.DataFrame:
    return load_rows(run, FIRST_NAME)


def load_summary(run: str | Path, mode: str) -> pd.DataFrame:
    return pd.read_csv(resolve_run(run) / summary_file(mode))


def load_kept_settings(run: str | Path) -> dict:
    """kept_settings.json: ``{"mode", "metric", "rule", "settings": [setting dicts]}`` (written by report.py)."""
    return json.loads((resolve_run(run) / KEPT_FILE).read_text(encoding="utf-8"))


def run_mode(run: str | Path) -> str:
    """The mode of a steer run, from the files it holds (the first mode whose rows file exists)."""
    d = resolve_run(run)
    for mode, f in ROW_FILES.items():
        if (d / f).exists():
            return mode
    raise FileNotFoundError(f"{d} has no rows file of any mode {MODES}")
