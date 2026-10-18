"""Merging the shards of a gap run (common/shard_merge.py) into one run: candidate_logp.jsonl is put together paper by
paper in the order of the paper list (the rows of a paper keep their order), the expected counts are added up,
and report.summarize_candidates rebuilds bin_table.csv, run.json and README.md. A gap row names no batch, so
the merged file equals an unsharded run's byte for byte.
"""

from __future__ import annotations

from pathlib import Path

from ...authorship.papers import load_candidate_papers
from ...common.runs import read_run_card
from ...common.shard_merge import MergeSpec, ShardMergeError, merge_shards
from ...common.shards import shard_dir
from ..prepare.results import load_candidates
from .report import summarize_candidates
from .results import CANDIDATE_LOGP_FILE, STAGE


def candidates_spec(settings: dict) -> MergeSpec:
    """The merge spec of a gap run with these ``settings`` (a shard's: ``limit``); the papers expected are those
    of the list that have candidate lists."""
    papers = load_candidate_papers(settings.get("limit"))
    index = {p["paper_id"]: i for i, p in enumerate(papers)}
    with_lists = set(load_candidates())
    return MergeSpec(stage=STAGE, row_files=lambda d: [CANDIDATE_LOGP_FILE] if (d / CANDIDATE_LOGP_FILE).exists() else [],
                     order_key=lambda file, row: (index[row["paper_id"]],), summarize=summarize_candidates,
                     expected_papers={CANDIDATE_LOGP_FILE: [p["paper_id"] for p in papers if p["paper_id"] in with_lists]})


def merge_gap(out_dir: str | Path, n: int) -> Path:
    """The merged gap run ``out_dir`` from its N shard folders next to it (``<name>.shard<K>of<N>``)."""
    out_dir = Path(out_dir)
    card = read_run_card(shard_dir(out_dir, 1, n))
    if card is None:
        raise ShardMergeError(f"shard 1 of {n} is missing: no run folder {shard_dir(out_dir, 1, n)}")
    merge_shards(candidates_spec(card.get("settings") or {}), out_dir, n)
    return out_dir
