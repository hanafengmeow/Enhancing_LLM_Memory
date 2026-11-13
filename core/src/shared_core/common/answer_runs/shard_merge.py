"""Shards of a run of answers merged into one run (the user, 2026-10-28: "多加一个分片的 common 代码").
Copied from gen_select/src/gen_select/common/shards.py (2026-11-13) for every experiment; the one change: the caller
passes the merged run's folder, settings, papers and papers file, which gen_select computed with its own answer_run.py
(run_tag, base_settings, run_papers) from its experiment file.

A run of answers can run as N shards at the same time, each a run of its own (``<date>_<model>_<tag>.shard<K>of<N>/``,
papers K, K+N, ... of the paper list: shards.take_shard).
``merge_shards`` then writes the merged run ``<date>_<model>_<tag>/`` that later steps read: it refuses unless every
shard exists, is complete, and has the merged run's settings (all but the shard) and model identity; the rows are
written in the paper order of the list, compressed when the step compresses, with run.json (settings ``shard``:
``{"merged_from": N}``, so a folder of an unsharded run under the same tag is refused; ``shards``: the shard runs) and
README. The
shard folders stay (raw data). A sharded run's draws differ from an unsharded run's (other batches, other seeds),
from the same distribution (experiments.md).
"""

from __future__ import annotations

from pathlib import Path

from ...llm.loading import IDENTITY_KEYS
from ..files import compress_jsonl, iter_jsonl_resume, jsonl_line, stored_path, temp_file_for, write_text_atomic
from ..runs import (COMPLETE, STARTED, RunConfigError, UpstreamError, check_settings, experiment_entry, file_entry,
                   finished_with_settings, read_run_card, run_ref, write_run_card)
from ..shards import SHARD_FIELD, SHARDS_FIELD, shard_dir


def check_shard_count(n: int) -> None:
    """Refuse (RunConfigError) a merge of fewer than 2 shards. A caller checks it BEFORE making the merged run's folder
    (runs.new_run_dir), so a refused merge leaves no empty folder; merge_shards checks it again."""
    if n < 2:
        raise RunConfigError(f"--merge-shards takes the number of shards, at least 2 (got {n})")


def merge_shards(step: str, run_dir: Path, run_settings: dict, papers: list[dict], papers_file: Path, experiment_file,
                 n: int, per_paper: int, out_name: str, compress: bool, readme) -> Path:
    """The merged run ``run_dir`` of the ``n`` shards of a run (see the module docstring). The caller checks ``n`` with
    ``check_shard_count`` and then makes ``run_dir`` with runs.new_run_dir (gen_select did both here). ``run_settings``:
    the settings every shard recorded but its shard (the run's settings and the step's; without the model identity);
    ``papers``: the run's papers in order, read from ``papers_file``, and the shards' rows must be exactly theirs,
    ``per_paper`` rows each, else the merge is refused before anything is written; ``experiment_file``: the experiment
    file the run came from. Returns ``run_dir``."""
    check_shard_count(n)
    # The merge is in the settings, so a folder of an unsharded run under the same tag is refused, never written into.
    settings = {**run_settings, SHARD_FIELD: {"merged_from": n}}
    if finished_with_settings(run_dir, settings, ignore=IDENTITY_KEYS):
        if compress and (run_dir / out_name).exists():         # stopped between COMPLETE and the compression
            compress_jsonl(run_dir / out_name)
        print(f"[{step}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, settings, ignore=IDENTITY_KEYS)
    shards = [shard_dir(run_dir, k, n) for k in range(1, n + 1)]
    cards = [read_run_card(d) for d in shards]
    problems = [f"{d.name}: {'missing' if c is None else 'not complete'}" for d, c in zip(shards, cards)
                if c is None or c.get("status") != COMPLETE]
    if problems:
        raise UpstreamError(f"cannot merge {run_ref(run_dir)}: " + "; ".join(problems))
    identity = {key: cards[0]["settings"].get(key) for key in IDENTITY_KEYS}
    want = {key: v for key, v in settings.items() if key not in (SHARD_FIELD, "n_papers")}
    for d, c in zip(shards, cards):
        mine = {key: v for key, v in c["settings"].items() if key not in (SHARD_FIELD, "n_papers", *IDENTITY_KEYS)}
        if mine != want or {key: c["settings"].get(key) for key in IDENTITY_KEYS} != identity:
            raise UpstreamError(f"{d.name} was run with other settings, model or chat template than {run_ref(run_dir)}")
    # Complete shards with these settings hold every paper of the list once, each paper's rows in plan order
    # (open_run takes the shard's papers, finish_run checks the rows): only the papers' order is restored here.
    rows: dict[str, list[str]] = {}
    for d in shards:
        for row in iter_jsonl_resume(d / out_name):
            rows.setdefault(row["paper_id"], []).append(jsonl_line(row))
    ids = [p["paper_id"] for p in papers]
    extra = sorted(set(rows) - set(ids))
    short = [i for i in ids if len(rows.get(i, [])) != per_paper]
    if extra or short:                     # papers given by the caller that do not fit the shards' rows: never merged
        raise UpstreamError(f"cannot merge {run_ref(run_dir)}: the shards hold rows of {len(extra)} papers not in the "
                            f"paper list {extra[:3]}, and {len(short)} papers of the list do not have {per_paper} rows "
                            f"{short[:3]}: the paper list is not the one the shards were run on")
    write_run_card(run_dir, status=STARTED, settings={**settings, **identity}, **experiment_entry(experiment_file),
                   inputs=[file_entry(papers_file)], expected={step: len(papers) * per_paper}, compressed=compress,
                   upstream_runs=[], **{SHARDS_FIELD: [run_ref(d) for d in shards]})
    out, tmp, written = run_dir / out_name, temp_file_for(run_dir / out_name), 0
    with open(tmp, "w", encoding="utf-8") as f:
        for p in papers:
            lines = rows[p["paper_id"]]
            f.write("".join(lines))
            written += len(lines)
    tmp.replace(out)
    card = write_run_card(run_dir, written={step: written})
    write_text_atomic(run_dir / "README.md", readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    if compress:
        compress_jsonl(out)
    print(f"[{step}] {run_ref(run_dir)} merged from {n} shards: {written} rows, file {stored_path(out).name}")
    return run_dir
