"""The recognize step (docs/discussions/codex/design/2026-12-16_name_selection_ab.md), ``run_recognize``: the model
recognises its own candidates of one bound people pool, by scheme A (binary: each spelling alone, Yes or No) or scheme
B (comparative: balanced windows, the model copies the names it picks), one score per spelling later; every raw
measurement is stored, nothing is selected or scored against the true authors here.

The experiment file names the method and, in its pools table, the people run of each model and K; the command line
picks the model and K (experiment.pool_ref). The pool is bound by that reference (common.pool_binding: the model, the
input files' sha256, complete; a paper absent from the sparse people run only as a confirmed empty pool, written as an
explicit row; the pool of the K asked for). The questions carry the title and the year only (answer.cohort.method_view). Rows are written batch by
batch and a stopped run resumes (shared_core.common.answer_runs.batches). Writes
data/runs/recognize/<date>_<model>_<method>-k<K>-<version>[-smoke<N>][-s<i>of<n>]/; the same command on a complete
run does nothing.

Refused before a run folder is made: the experiment file's checks (experiment.py); a model or K without a pool; a
pool that does not bind; for scheme B a spelling a reply could not name exactly (comparative.check_shown: outer white
space, a ";" for multi replies, a duplicate, the reserved empty reply). Then: a run folder holding other settings, or
written by code that can change its rows (--accept-code-change REASON: recorded).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from shared_core.common.answer_runs.batches import append_batches, count_rows, plan_batches
from shared_core.common.config import model_spec, path
from shared_core.common.files import compress_jsonl, read_jsonl_resume, sha256_file, write_jsonl, write_text_atomic
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, check_settings, default_tag, experiment_entry,
                                     file_entry, finished_with_settings, new_run_dir, write_run_card)
from shared_core.common.shards import shard_card, take_shard
from shared_core.llm.generation import stop_token_ids
from shared_core.llm.loading import IDENTITY_KEYS, load_model, model_identity
from shared_core.recognition.registry import method
from shared_core.recognition.settings import METHOD_KEYS

from ..answer.cohort import method_view
from ..answer.results import load_inputs
from ..common.decoding import turn_end_ids
from ..common.pool_binding import bind_people_pool
from ..common.tagged_runs import shard_tag
from .candidates import questions
from .experiment import load_experiment, pool_ref
from .passes import binary_pass, comparative_pass
from .prompts import template_file
from .results import PAPERS_FILE, ROWS, STEP, run_readme


def run_recognize(exp_name: str | Path, model_key: str, k: int, shard: tuple[int, int] | None = None,
                  limit: int | None = None, accept_code_change: str | None = None, model=None, tokenizer=None) -> Path:
    """The recognize run of an experiment file for ``model_key`` (a key of models.yaml) and the pool of ``k`` starts,
    or shard i of n of it (papers i-1, i-1+n, ...); ``limit``: the first N papers only (tag ``-smoke<N>``). Returns
    the run folder."""
    exp = load_experiment(exp_name)
    ref = pool_ref(exp, model_key, k)
    papers_files = [path("data") / "inputs" / f for f in exp["papers"]]
    every = [method_view(p) for p in load_inputs(papers_files)]            # the title and the year: no true author
    bound = bind_people_pool(ref, model_key, papers_files, [p["paper_id"] for p in every], k=k)
    suffix = "" if limit is None else f"-{default_tag(limit)}"              # default_tag refuses a limit below 1
    chosen = every if limit is None else every[:limit]
    papers = take_shard(chosen, shard)
    if not papers:
        raise RunConfigError("no papers")
    qs = questions(papers, bound["options"], bound["empty"])
    name = exp["method"]
    if name == "comparative":
        for q in qs:
            try:
                if q.candidates:
                    method(name).check_shown([c.text for c in q.candidates], exp["reply_format"], exp["empty_reply"])
            except ValueError as e:
                raise RunConfigError(f"paper {q.question_id}: {e}") from None
    template = template_file(exp["prompt"])
    settings = {"model": model_key, "method": name, "version": exp["version"], "k": k, "pool_run": bound["people_run"],
                "lists_run": bound["lists_run"], "prompt": exp["prompt"], "prompt_sha256": sha256_file(template),
                "papers_files": [file_entry(f)["file"] for f in papers_files],
                "papers_sha256": [sha256_file(f) for f in papers_files], "batch_size": exp["batch_size"],
                **{key: exp[key] for key in METHOD_KEYS[name]}, "limit": limit, "shard": shard_card(shard),
                "n_papers": len(papers), "n_papers_all": len(chosen)}
    run_dir = new_run_dir(STEP, model_key, shard_tag(f"{name}-k{k}-{exp['version']}{suffix}", shard))
    out_name = ROWS[name][0]
    if finished_with_settings(run_dir, settings, ignore=IDENTITY_KEYS):
        _compress(run_dir, out_name)                                       # a stop after complete, before compression
        print(f"[{STEP}] {run_dir.name} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, settings, ignore=IDENTITY_KEYS, accept_code_change=accept_code_change)
    if model is None:
        model, tokenizer = load_model(model_spec(model_key)["hf_id"])
    settings = {**settings, **model_identity(model, tokenizer)}
    check_settings(run_dir, settings)                                     # the model identity too, now it is known
    stops = stop_token_ids(model, tokenizer) | turn_end_ids(tokenizer) if name == "comparative" else None   # EOS or turn end
    if name == "binary":
        items, key_of, row_key, answer = binary_pass(exp, qs, template, model, tokenizer)
    else:
        items, key_of, row_key, answer = comparative_pass(exp, qs, template, model, tokenizer, k, stops)
    chain = bound["chain"]
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(exp["file"]),
                   inputs=[*(file_entry(f) for f in papers_files), file_entry(template)],
                   upstream_runs=[chain["people"], chain["lists"], *([chain["judge"]] if chain["judge"] else []), *chain["answer"]],
                   upstream_chain=chain, expected={out_name: len(items)},
                   **({"stop_ids": sorted(stops)} if stops is not None else {}))
    append_batches(run_dir / out_name, plan_batches(items, exp["batch_size"]), key_of, answer, STEP, ROWS[name][1],
                   row_key=row_key)
    if not (run_dir / out_name).exists():
        (run_dir / out_name).touch()                     # a shard of confirmed empty pools only asks nothing: an empty file
    return _finish(run_dir, out_name, qs, len(items), name)


def _finish(run_dir: Path, out_name: str, qs: list, expected: int, name: str) -> Path:
    """The rows counted against the plan (recomputed from the file, never read from a card), the papers file, the
    counts, README, complete; the files compressed last."""
    n = count_rows(run_dir / out_name)
    if n != expected:
        raise RunConfigError(f"{run_dir.name}: {n} rows written, {expected} planned: the run is not complete")
    write_jsonl(run_dir / PAPERS_FILE, [{"paper_id": q.question_id, "n_candidates": len(q.candidates),
                                         "candidate_ids": [c.candidate_id for c in q.candidates],
                                         "texts": [c.text for c in q.candidates], "empty_pool": not q.candidates}
                                        for q in qs])
    written = {"papers": len(qs), "empty_pools": sum(not q.candidates for q in qs)}
    if name == "binary":
        written["candidates"] = n
    else:
        statuses = Counter(r["status"] for r in read_jsonl_resume(run_dir / out_name))
        written.update(windows=n, statuses=dict(sorted(statuses.items())))
    card = write_run_card(run_dir, written=written)
    write_text_atomic(run_dir / "README.md", run_readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    _compress(run_dir, out_name)
    print(json.dumps({"run": str(run_dir), **written}))
    return run_dir


def _compress(run_dir: Path, out_name: str) -> None:
    """Compress the run's plain files left (the rows and the papers file); a file already compressed is left."""
    for f in (out_name, PAPERS_FILE):
        if (run_dir / f).exists():
            compress_jsonl(run_dir / f)
