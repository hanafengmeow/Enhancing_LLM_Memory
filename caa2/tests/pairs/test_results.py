"""results.py: the loaders read complete runs only and refuse a row without the columns; the README names every column."""

import json
import subprocess
from pathlib import Path

import pytest
from shared_core.common.config import runs_dir
from shared_core.common.runs import UpstreamError, write_run_card

from caa2.pairs.results import PAIR_COLUMNS, PAIRS_FILE, SUMMARY_COLUMNS, load_pairs, run_readme


def test_load_pairs_refuses_an_incomplete_run_another_step_and_a_row_without_the_columns():
    d = runs_dir("pairs") / "2026-01-01_qwen3-32b_x"
    d.mkdir(parents=True)
    write_run_card(d, status="started", settings={})
    with pytest.raises(UpstreamError, match="no complete"):
        load_pairs("pairs/2026-01-01_qwen3-32b_x")
    with pytest.raises(UpstreamError, match="not a run of the pairs step"):
        load_pairs("greedy/2026-01-01_qwen3-32b_x")
    (d / PAIRS_FILE).write_text(json.dumps({"paper_id": "p", "y_plus": "A"}) + "\n", encoding="utf-8")
    write_run_card(d, status="complete")
    with pytest.raises(UpstreamError, match="lacks"):
        load_pairs("pairs/2026-01-01_qwen3-32b_x")
    with pytest.raises(UpstreamError, match="no complete"):
        load_pairs("pairs/2026-01-01_qwen3-32b_missing")


def test_the_pairs_file_is_ignored_by_git():
    """pairs.jsonl goes to Hugging Face, never to git (the user, 2026-11-12); the review of that day found the
    .gitignore pattern dead because of a trailing comment."""
    repo = Path(__file__).resolve().parents[3]
    for name in ("pairs.jsonl", "pairs.jsonl.gz"):
        done = subprocess.run(["git", "check-ignore", "-q", f"caa2/data/runs/pairs/2026-01-01_qwen3-32b_x/{name}"],
                              cwd=repo, capture_output=True)
        assert done.returncode == 0, f"{name} is not ignored by .gitignore"
    assert subprocess.run(["git", "check-ignore", "-q", "caa2/data/runs/pairs/2026-01-01_qwen3-32b_x/summary.csv"],
                          cwd=repo, capture_output=True).returncode == 1


def test_the_readme_names_every_column_of_both_files():
    text = run_readme({"run_id": "r", "status": "complete", "settings": {"model": "qwen3-32b", "parts": ["build"]},
                       "inputs": [{"file": "caa2/data/inputs/split_v3.csv", "sha256": "0123456789"}], "expected": {"pairs": 2}})
    assert all(f"| {c} |" in text for c in (*PAIR_COLUMNS, *SUMMARY_COLUMNS)) and "split_v3.csv (01234567)" in text
