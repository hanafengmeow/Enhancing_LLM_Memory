"""Shards of a run of answers merged into one run (the user, 2026-10-28: "多加一个分片的 common 代码").

A run of answers (greedy or sample) can run as N shards at the same time, each a run of its own
(``<date>_<model>_<tag>.shard<K>of<N>/``, papers K, K+N, ... of the paper list: answer_run.open_run with ``shard``).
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

from shared_core.common.files import compress_jsonl, iter_jsonl_resume, jsonl_line, stored_path, temp_file_for, write_text_atomic
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, UpstreamError, check_settings, experiment_entry,
                                     file_entry, finished_with_settings, new_run_dir, read_run_card, run_ref, write_run_card)
from shared_core.common.shards import SHARD_FIELD, SHARDS_FIELD, shard_dir
from shared_core.llm.loading import IDENTITY_KEYS

from .answer_run import base_settings, run_papers, run_tag


def merge_shards(step: str, exp: dict, n: int, limit, tag, per_paper: int, out_name: str, compress: bool,
                 step_settings: dict, readme) -> Path:
    """The merged run of the ``n`` shards of ``exp``'s run (see the module docstring). Returns its folder."""
    if n < 2:
        raise RunConfigError(f"--merge-shards takes the number of shards, at least 2 (got {n})")
    papers_file, papers = run_papers(exp, limit, None)
    run_dir = new_run_dir(step, exp["model"], run_tag(exp, limit, tag))
    # The merge is in the settings, so a folder of an unsharded run under the same tag is refused, never written into.
    settings = {**base_settings(exp, papers_file, len(papers), limit), **step_settings, SHARD_FIELD: {"merged_from": n}}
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
    write_run_card(run_dir, status=STARTED, settings={**settings, **identity}, **experiment_entry(exp["file"]),
                   inputs=[file_entry(papers_file)], expected={step: len(papers) * per_paper}, compressed=compress,
                   upstream_runs=[], **{SHARDS_FIELD: [run_ref(d) for d in shards]})
    out, tmp, written = run_dir / out_name, temp_file_for(run_dir / out_name), 0
    with open(tmp, "w", encoding="utf-8") as f:
        for p in papers:
            lines = rows.get(p["paper_id"], [])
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
    shards = [shard_dir(run_dir, k, n) for k in range(1, n + 1)]
    cards = [read_run_card(d) for d in shards]
    problems = [f"{d.name}: {'missing' if c is None else 'not complete'}" for d, c in zip(shards, cards)
                if c is None or c.get("status") != COMPLETE]
    if problems:
        raise UpstreamError(f"cannot merge {run_ref(run_dir)}: " + "; ".join(problems))
    identity = {key: cards[0]["settings"].get(key) for key in IDENTITY_KEYS}
    for d, c in zip(shards, cards):
        mine = {key: v for key, v in c["settings"].items() if key not in (SHARD_FIELD, "n_papers", *IDENTITY_KEYS)}
        want = {key: v for key, v in settings.items() if key not in (SHARD_FIELD, "n_papers")}
        if mine != want or {key: c["settings"].get(key) for key in IDENTITY_KEYS} != identity:
            raise UpstreamError(f"{d.name} was run with other settings, model or chat template than {run_ref(run_dir)}")
    rows: dict[str, list[dict]] = {}
    for d in shards:
        for row in iter_jsonl_resume(d / out_name):
            rows.setdefault(row["paper_id"], []).append(row)
    order = [p["paper_id"] for p in papers]
    wrong = [p for p in order if len(rows.get(p, [])) != per_paper] + sorted(set(rows) - set(order))
    if wrong:
        raise RunConfigError(f"the shards of {run_ref(run_dir)} do not hold every paper once with {per_paper} rows: "
                             f"{len(wrong)} papers, e.g. {wrong[:3]}")
    write_run_card(run_dir, status=STARTED, settings={**settings, **identity}, **experiment_entry(exp["file"]),
                   inputs=[file_entry(papers_file)], expected={step: len(papers) * per_paper}, compressed=compress,
                   upstream_runs=[], **{SHARDS_FIELD: [run_ref(d) for d in shards]})
    out, tmp = run_dir / out_name, temp_file_for(run_dir / out_name)
    with open(tmp, "w", encoding="utf-8") as f:
        for p in order:
            f.write("".join(jsonl_line(r) for r in sorted(rows[p], key=lambda r: r.get("sample_index", 0))))
    tmp.replace(out)
    card = write_run_card(run_dir, written={step: len(order) * per_paper})
    write_text_atomic(run_dir / "README.md", readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    if compress:
        compress_jsonl(out)
    print(f"[{step}] {run_ref(run_dir)} merged from {n} shards: {len(order)} papers, file {stored_path(out).name}")
    return run_dir
