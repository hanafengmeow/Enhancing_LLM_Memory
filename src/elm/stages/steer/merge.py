"""Merging the shards of a steer run (common/shard_merge.py: one shard = a share of the papers, every setting) into one
run: the rows files are put together in the order an unsharded run writes them (score mode: each score shard
``scores/<layer and position>.jsonl`` by paper, then setting; the generate modes: by setting, then paper),
``grid.json`` (identical in every shard) is copied, ``scores/index.json`` is rebuilt, and report.summarize
rebuilds the summaries, kept_settings.json, run.json and README.md on all the papers. The merged score shards
equal an unsharded run's byte for byte (``batch_id`` names the paper and the push group); the generate modes'
``batch_id`` (the setting and the batch inside the shard) differs. Before anything is written, each shard's rows are
counted against what its settings and its share of the papers give (``expected_rows``: a shard's card records no
such count, so the shards of older code are read the same way); a shard with a setting missing or a row twice is
refused although its card says complete.
"""

from __future__ import annotations

from pathlib import Path

from ...common.files import stored_path
from ...common.runs import read_run_card
from ...common.shard_merge import MergeSpec, ShardMergeError, merge_shards
from ...common.shards import shard_dir, take_shard
from .report import summarize
from .results import (BASELINE, GRID_FILE, N_KNOWN_PAPERS, ROW_FILES, SCORE, SCORES_DIR, SHARD_SUFFIX, STAGE, list_shards,
                      load_grid, shard_name)
from .settings import Setting
from .shards import ScoreStore

REWRITTEN = ("mode", N_KNOWN_PAPERS, "n_papers_by_group", "n_settings", "n_settings_tried", "n_kept", "kept_reason", "keep_note")


def steer_spec(mode: str, rule: dict | None, papers: list[dict], grid: list[dict], with_candidates,
               n_shards: int | None = None) -> MergeSpec:
    """The merge spec of a steer run: ``mode``, the keep ``rule``, the run's ``papers`` (split/results.papers_of,
    with their group, in list order), its ``grid`` (grid.json: the baseline first) and, in score mode, the ids of
    the papers that have candidate lists (``with_candidates``: only those get rows). With ``n_shards`` the rows each
    shard's file must hold are computed (the shard's papers by common/shards.take_shard, times the settings written
    to that file: every setting and the baseline in a generate mode; the settings of its layer and position, or the
    baseline alone, in a score shard); without it the rows are not counted."""
    index = {p["paper_id"]: i for i, p in enumerate(papers)}
    order = {g["setting_id"]: i for i, g in enumerate(grid)}
    settings = [Setting.from_dict(g) for g in grid if g["setting_id"] != BASELINE]
    groups = {p["paper_id"]: p["group"] for p in papers}
    sizes = {p["paper_id"]: len(p["authors"]) for p in papers}

    def order_key(file: str, row: dict) -> tuple:
        paper, setting = index[row["paper_id"]], order.get(row["setting_id"], len(order))
        return (paper, setting) if mode == SCORE else (setting, paper)

    def row_files(d: Path) -> list[str]:
        if mode == SCORE:
            return [f"{SCORES_DIR}/{f.name}" for f in list_shards(d)]
        return [ROW_FILES[mode]] if stored_path(d / ROW_FILES[mode]).exists() else []   # plain, or compressed once complete

    def summarize_merged(d: Path):
        if mode == SCORE:
            ScoreStore(d, settings).write_index()
        return summarize(d, mode, rule, groups, sizes)

    scored = [p["paper_id"] for p in papers if p["paper_id"] in set(with_candidates or ())]
    if mode == SCORE:
        with_rows, per_file = scored, {f"{SCORES_DIR}/{BASELINE}{SHARD_SUFFIX}": 1}
        for s in settings:
            file = f"{SCORES_DIR}/{shard_name(s.layer, s.position)}{SHARD_SUFFIX}"
            per_file[file] = per_file.get(file, 0) + 1
    else:
        with_rows, per_file = [p["paper_id"] for p in papers], {ROW_FILES[mode]: len(grid)}
    expected = {f"{SCORES_DIR}/{BASELINE}.jsonl": scored} if mode == SCORE else {ROW_FILES[mode]: [p["paper_id"] for p in papers]}

    def expected_rows(file: str, k: int) -> int | None:
        if n_shards is None or file not in per_file:
            return None
        share = set(take_shard([p["paper_id"] for p in papers], (k, n_shards)))
        return per_file[file] * sum(1 for pid in with_rows if pid in share)

    return MergeSpec(stage=STAGE, row_files=row_files, order_key=order_key, summarize=summarize_merged,
                     expected_papers=expected, copied_files=(GRID_FILE,), rewritten_fields=REWRITTEN, expected_rows=expected_rows)


def merge_steer(out_dir: str | Path, n: int, mode: str, rule: dict | None, papers: list[dict], with_candidates=None) -> Path:
    """The merged steer run ``out_dir`` from its N shard folders next to it (``<name>.shard<K>of<N>``); ``papers``
    are the run's papers as run_steer chose them for the whole (unsharded) run."""
    out_dir = Path(out_dir)
    first = shard_dir(out_dir, 1, n)
    if read_run_card(first) is None or not (first / GRID_FILE).exists():
        raise ShardMergeError(f"shard 1 of {n} is missing or has no {GRID_FILE}: {first}")
    merge_shards(steer_spec(mode, rule, papers, load_grid(first), with_candidates, int(n)), out_dir, n)
    return out_dir
