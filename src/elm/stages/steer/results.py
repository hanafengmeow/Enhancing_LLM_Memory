"""What a steer run (Step 3) leaves for the later stages: its file names, their columns, and loaders."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ...common.runs import resolve_run

STAGE = "steer"

RESULTS_FILE = "steer_results.jsonl"
COMPARISON_FILE = "comparison.csv"
BINS_FILE = "comparison_by_bin.csv"
BASELINE = "none"               # the vector name of the alpha-0 baseline

RESULT_KEYS = ("vector", "layer", "alpha", "paper_id", "citation_bin", "split", "generated_text",
               "m", "h", "u", "hr2", "hr4", "hr5", "perfect", "n_names", "logp_true_total", "logp_true_mean")
_SUMMARY = ("n", "open_perfect_%", "mean_hr2", "mean_hr4", "mean_hr5", "mean_m", "mean_h", "mean_n_names",
            "mean_logp_true")
COMPARISON_COLUMNS = ("vector", "layer", "alpha", *_SUMMARY, "d_perfect_%", "d_hr2", "d_logp_true")
BIN_COLUMNS = ("vector", "layer", "alpha", "citation_bin", *_SUMMARY)

# The fast layer screen (--score-only): no answer is generated, only log p(true list) under steering.
SCORES_FILE = "steer_scores.jsonl"
LAYER_FILE = "layer_scores.csv"
SCORE_KEYS = ("vector", "layer", "alpha", "paper_id", "citation_bin", "split", "logp_true_total", "logp_true_mean")
LAYER_COLUMNS = ("vector", "layer", "alpha", "n", "mean_logp_true", "d_logp_true", "share_improved")

# Every column this stage writes, per file (checked against README.md by tests/test_architecture.py).
WRITTEN_COLUMNS = {RESULTS_FILE: RESULT_KEYS, COMPARISON_FILE: COMPARISON_COLUMNS, BINS_FILE: BIN_COLUMNS,
                   SCORES_FILE: SCORE_KEYS, LAYER_FILE: LAYER_COLUMNS}


def load_results(run: str | Path) -> pd.DataFrame:
    """steer_results.jsonl of a steer run (a reference such as ``steer/<run id>``, or its folder)."""
    return pd.read_json(resolve_run(run) / RESULTS_FILE, lines=True, dtype={"paper_id": str})


def load_comparison(run: str | Path) -> pd.DataFrame:
    """comparison.csv of a steer run: one row per (vector, layer, alpha)."""
    return pd.read_csv(resolve_run(run) / COMPARISON_FILE)


def load_layer_scores(run: str | Path) -> pd.DataFrame:
    """layer_scores.csv of a score-only steer run: one row per (vector, layer, alpha)."""
    return pd.read_csv(resolve_run(run) / LAYER_FILE)
