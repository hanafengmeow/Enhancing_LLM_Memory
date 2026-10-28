"""What a greedy run writes and how a later step reads it: the file, every column with its meaning, the loader
``load_greedy`` and the run's README.

    data/runs/greedy/<date>_<model>_<tag>/greedy.jsonl   one greedy answer per paper
"""

from __future__ import annotations

from pathlib import Path

from shared_core.common.files import read_jsonl

from ..common.answer_run import complete_run_dir, readme_text

STEP = "greedy"
GREEDY_FILE = "greedy.jsonl"
GREEDY_COLUMNS = {
    "paper_id": "the paper (papers_9108.csv)",
    "batch_index": "which batch answered it (0, 1, ...; batch_size papers each, in paper order)",
    "text": "the answer exactly as the model wrote it, special tokens left out, cut at the first end token",
    "finish_reason": "stop (the model ended the answer) or length (cut at max_new_tokens)",
    "n_tokens": "the answer's tokens, up to its end token",
}


def load_greedy(ref: str | Path) -> list[dict]:
    """The greedy answers of a complete greedy run, one row per paper."""
    return read_jsonl(complete_run_dir(ref, STEP, GREEDY_FILE) / GREEDY_FILE)


def run_readme(card: dict) -> str:
    return readme_text(card, "one greedy answer per paper", GREEDY_FILE, "paper", GREEDY_COLUMNS)
