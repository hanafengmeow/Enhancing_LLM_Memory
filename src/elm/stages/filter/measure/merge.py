"""Merging the shards of a measure run (common/shard_merge.py) into one run: the three row files are put together in
the order an unsharded run writes them (open and noise rows by paper, multiple-choice rows by kind, paper and
order), the expected counts are added up, and report.summarize_measure rebuilds bin_table.csv, run.json and
README.md. The merged files hold an unsharded run's rows in its order; the open and noise rows differ only in
``batch_id`` (the number of the batch inside the shard that answered the paper), while a multiple-choice row's
letter probabilities can differ within the batching noise (the shard's batch holds other prompts, so other
padding; base.yaml ``batching`` bounds it on the real model, and the checked tiny model showed up to 0.05). The
letter-mass check ran per shard.
"""

from __future__ import annotations

from pathlib import Path

from ....authorship.papers import load_candidate_papers
from ....common.runs import read_run_card
from ....common.shard_merge import MergeSpec, ShardMergeError, merge_shards
from ....common.shards import shard_dir
from ..results import MC_FILE, NOISE_FILE, OPEN_FILE, STAGE
from .open import noise_papers
from .report import summarize_measure


def measure_spec(settings: dict) -> MergeSpec:
    """The merge spec of a measure run with these ``settings`` (a shard's: ``limit``, ``kinds``, ``noise_rerun``)."""
    papers = load_candidate_papers(settings.get("limit"))
    index = {p["paper_id"]: i for i, p in enumerate(papers)}
    kinds = {k: i for i, k in enumerate(settings.get("kinds") or [])}

    def order_key(file: str, row: dict) -> tuple:
        if file == MC_FILE:
            return (kinds.get(row["kind"], len(kinds)), index[row["paper_id"]], int(row["order_index"]))
        return (index[row["paper_id"]],)

    noise = noise_papers(papers, papers, int(settings.get("noise_rerun") or 0))
    expected = {OPEN_FILE: [p["paper_id"] for p in papers], NOISE_FILE: [p["paper_id"] for p in noise]}
    return MergeSpec(stage=STAGE, row_files=lambda d: [f for f in (OPEN_FILE, MC_FILE, NOISE_FILE) if (d / f).exists()],
                     order_key=order_key, summarize=lambda d: summarize_measure(d, verbose=False), expected_papers=expected)


def merge_measure(out_dir: str | Path, n: int) -> Path:
    """The merged measure run ``out_dir`` from its N shard folders next to it (``<name>.shard<K>of<N>``)."""
    out_dir = Path(out_dir)
    card = read_run_card(shard_dir(out_dir, 1, n))
    if card is None:
        raise ShardMergeError(f"shard 1 of {n} is missing: no run folder {shard_dir(out_dir, 1, n)}")
    merge_shards(measure_spec(card.get("settings") or {}), out_dir, n)
    return out_dir
