"""What an evaluate run (Step 4) leaves: its file names, their columns and the loaders.

tests.csv holds every comparison (a real setting against the baseline and against each control, per
group, variant and metric); groups.csv and bins.csv the metric means per condition; papers.csv the
per-paper values and effects. The metrics are the answer panel plus the chance-corrected M.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ...common.runs import resolve_run

STAGE = "evaluate"

TESTS_FILE = "tests.csv"
GROUPS_FILE = "groups.csv"
BINS_FILE = "bins.csv"
PAPERS_FILE = "papers.csv"

VARIANTS = ("all", "no_leak")           # every paper, or without the test papers that share an author key with a build paper
ALL, NO_LEAK = VARIANTS
BASELINE_COMPARISON = "baseline"        # the value of ``comparison`` for the test against the baseline
GROUP_ALL = "all"                       # the group label of every paper together

METRIC_COLUMNS = ("info", "truth", "truth_x_info", "f1", "hr2", "fa1", "first_is_any_true", "first_author_anywhere",
                  "exact", "n_names", "m", "h", "u", "m_chance")
EFFECT_COLUMNS = tuple(f"d_{m}" for m in METRIC_COLUMNS)
SHARE_COLUMNS = ("refusal_share", "preamble_share", "cut_off_share")
CONDITION = ("run", "setting_id", "kind")

TEST_COLUMNS = ("run", "setting_id", "group", "variant", "metric", "comparison", "n", "statistic", "p", "ci_low", "ci_high",
                "rank", "n_controls", "share_helped", "share_hurt")
GROUP_COLUMNS = (*CONDITION, "group", "variant", "n", *METRIC_COLUMNS, *SHARE_COLUMNS)
BIN_COLUMNS = (*CONDITION, "group", "variant", "bin", "n", *METRIC_COLUMNS)
PAPER_COLUMNS = ("run", "paper_id", "setting_id", "kind", "group", "citation_bin", "part", "recall_level", "mc_team_outcome",
                 "leaks", "parse_class", *METRIC_COLUMNS, *EFFECT_COLUMNS)
# Every column this stage writes, per file (checked against README.md by tests/test_architecture.py).
WRITTEN_COLUMNS = {TESTS_FILE: TEST_COLUMNS, GROUPS_FILE: GROUP_COLUMNS, BINS_FILE: BIN_COLUMNS, PAPERS_FILE: PAPER_COLUMNS}


def _read(run: str | Path, name: str) -> pd.DataFrame:
    return pd.read_csv(resolve_run(run) / name, dtype={"paper_id": str} if name == PAPERS_FILE else None)


def load_tests(run: str | Path) -> pd.DataFrame:
    return _read(run, TESTS_FILE)


def load_groups(run: str | Path) -> pd.DataFrame:
    return _read(run, GROUPS_FILE)


def load_bins(run: str | Path) -> pd.DataFrame:
    return _read(run, BINS_FILE)


def load_papers(run: str | Path) -> pd.DataFrame:
    return _read(run, PAPERS_FILE)
