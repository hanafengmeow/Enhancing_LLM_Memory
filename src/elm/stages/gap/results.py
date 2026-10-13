"""What a gap run (Step 1.5) leaves for the later stages: its file names, their columns, and the
per-paper margins (the weights of the ``wmean`` vectors)."""

from __future__ import annotations

from pathlib import Path

from ...common.files import read_jsonl
from ...common.runs import resolve_run

STAGE = "gap"

RESULTS_FILE = "logprobs.jsonl"
BINS_FILE = "bin_table.csv"

RESULT_KEYS = ("paper_id", "citation_bin", "logp_true_total", "logp_true_mean", "n_tokens_true",
               "logp_own_total", "logp_own_mean", "n_tokens_own", "margin")
BIN_COLUMNS = ("bin", "n", "logp_true_total", "logp_true_mean", "logp_own_total", "logp_own_mean",
               "margin", "frac_true_more_likely")
# Every column this stage writes, per file (checked against README.md by tests/test_architecture.py).
WRITTEN_COLUMNS = {RESULTS_FILE: RESULT_KEYS, BINS_FILE: BIN_COLUMNS}


def load_margins(run: str | Path) -> dict[str, float]:
    """``{paper_id: margin}`` from a gap run (a reference such as ``gap/<run id>``, or its folder)."""
    out = {}
    for r in read_jsonl(resolve_run(run) / RESULTS_FILE):
        if r.get("margin") is not None:
            out[r["paper_id"]] = float(r["margin"])
    return out
