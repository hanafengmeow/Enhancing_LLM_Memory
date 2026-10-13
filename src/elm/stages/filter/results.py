"""What a filter run (Step 1) leaves for the later stages: its file names, their columns, and the
loaders (paper groups, the model's open answers)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ...common import config
from ...common.files import read_jsonl
from ...common.runs import resolve_run

STAGE = "filter"

MC_FILE = "mc_results.jsonl"
OPEN_FILE = "open_results.jsonl"
GROUPS_FILE = "paper_groups.csv"
BINS_FILE = "bin_table.csv"
COMPARISON_FILE = "comparison.csv"      # written by compare.py into a <date>_compare-<name> run

# The columns of each file (checked against README.md by tests/test_architecture.py).
MC_KEYS = ("paper_id", "mode", "shuffle", "order", "correct_label", "probs", "chosen", "correct",
           "prob_correct", "answer_text", "provider", "cache_key")
OPEN_KEYS = ("paper_id", "citation_bin", "generated_text", "provider", "cache_key", "m", "h", "u",
             "hr2", "hr4", "hr5", "perfect", "n_names", "matched", "hallucinated", "unretrieved")
GROUP_COLUMNS = ("paper_id", "title", "year", "field", "citations", "citation_bin", "n_authors",
                 "mc_v1_acc", "mc_v1_all_correct", "mc_v2_acc", "mc_v2_all_correct",
                 "mc_no_title_acc", "mc_no_title_all_correct", "mc_collab_acc", "mc_collab_all_correct",
                 "generated_text", "m", "h", "u", "hr2", "hr4", "hr5", "perfect", "n_names",
                 "knows", "cant_say", "group", "knows_strict", "knows_hard", "group_strict")
BIN_COLUMNS = ("bin", "n", "mc_v1_acc", "mc_v1_both_right_%", "mc_v2_both_right_%", "mc_no_title_both_right_%",
               "mc_collab_both_right_%", "n_collab", "open_perfect_%", "mean_hr2", "n_knows_but_cant_say",
               "n_kbcs_strict", "n_knows_hard")
COMPARISON_COLUMNS = ("run", "n_papers", "mc_v1_both_right_%", "mc_v2_both_right_%", "mc_no_title_both_right_%",
                      "mc_collab_both_right_%", "open_perfect_%", "mean_hr2", "n_knows_but_cant_say",
                      "n_kbcs_strict", "n_knows_hard", "n_knows_and_says", "n_does_not_know")
WRITTEN_COLUMNS = {MC_FILE: MC_KEYS, OPEN_FILE: OPEN_KEYS, GROUPS_FILE: GROUP_COLUMNS,
                   BINS_FILE: BIN_COLUMNS, COMPARISON_FILE: COMPARISON_COLUMNS}


def cache_dir() -> Path:
    """data/cache/filter/ -- one JSON file per OpenRouter request (resume cache, deletable)."""
    return config.cache_dir(STAGE)


def list_runs() -> list[Path]:
    """Every run folder in data/runs/filter/ that has both answer files."""
    d = config.runs_dir(STAGE)
    if not d.is_dir():
        return []
    return sorted(p for p in d.iterdir()
                  if p.is_dir() and (p / MC_FILE).exists() and (p / OPEN_FILE).exists())


def load_paper_groups(run: str | Path) -> pd.DataFrame:
    """paper_groups.csv of a filter run (a run reference such as ``filter/2026-10-05_qwen3-32b_full``, or its folder)."""
    return pd.read_csv(resolve_run(run) / GROUPS_FILE, dtype={"paper_id": str})


def load_open_answers(run: str | Path, paper_ids=None) -> dict[str, str]:
    """``{paper_id: the model's open answer (generated_text)}`` of a filter run, optionally only some papers."""
    want = set(paper_ids) if paper_ids is not None else None
    return {r["paper_id"]: r["generated_text"] for r in read_jsonl(resolve_run(run) / OPEN_FILE)
            if want is None or r["paper_id"] in want}
