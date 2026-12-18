"""The greedy step (README.md), ``run_greedy``: for each paper of the input files (or of one shard of them) one greedy
answer to the open question, generated on its own (never taken from a forced start), with its token ids and their log
probabilities (answers.py). The same question and decoding as the answer step's forced starts: the open question in
the run's model's chat template from a paper's title and year (shared_core.prompt.open_prompt), plain greedy decoding
(common.decoding.GREEDY), the same stop tokens, the experiment file's answer limit. Written one batch at a time and
resumable by batch (shared_core.common.answer_runs.batches) into data/runs/greedy/<date>_<model>_<tag>[-s<i>of<n>]/.

Refused: an experiment file with a key missing or unknown or a value out of range; an input row without a field,
twice, or without a true author (answer.cohort); for the inputs' model, a stored question that is not the open
question the model is asked here; a run folder holding other settings, other code (unless --accept-code-change), or
another model.
"""

from __future__ import annotations

import json
from pathlib import Path

from shared_core.common.answer_runs.batches import append_batches, count_rows, plan_batches
from shared_core.common.config import model_spec, path
from shared_core.common.files import compress_jsonl, sha256_file, write_text_atomic
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, check_settings, default_tag, experiment_entry,
                                     file_entry, finished_with_settings, new_run_dir, read_run_card, run_ref, write_run_card)
from shared_core.common.shards import shard_card, take_shard
from shared_core.llm.loading import IDENTITY_KEYS, load_model, model_identity
from shared_core.prompt import open_prompt

from ..answer.cohort import method_view, read_all
from ..answer.model_profile import INPUTS_MODEL, asks_stored_question
from ..common.decoding import GREEDY
from ..common.experiment_files import check_counts, check_papers_text_model, read_experiment
from ..common.tagged_runs import shard_tag
from .answers import greedy_rows
from .results import GREEDY_COLUMNS, GREEDY_FILE, STEP, run_readme

COUNTS = ("max_new_tokens", "batch_size")
KEYS = ("description", "step", "model", "tag", "papers", *COUNTS)
SCORING = "teacher_forced"          # settings.scoring: token_logps come from one forward pass over question + ids


def load_experiment(name: str | Path) -> dict:
    """Every key of KEYS present and none other (no default in code), each checked; returns them with ``file``."""
    exp, file = read_experiment(name, KEYS, STEP)
    check_counts(exp, file, COUNTS)
    check_papers_text_model(exp, file)
    return {**exp, "file": file}


def run_settings(exp: dict, papers_files: list[Path], n_papers: int, limit: int | None, shard: tuple[int, int] | None) -> dict:
    """The settings a greedy run records (all but the model identity, known once the model is loaded)."""
    return {"model": exp["model"], **{k: exp[k] for k in COUNTS}, "decoding": GREEDY, "scoring": SCORING,
            "papers_files": [file_entry(f)["file"] for f in papers_files], "papers_sha256": [sha256_file(f) for f in papers_files],
            "limit": limit, "shard": shard_card(shard), "n_papers": n_papers}


def run_greedy(exp_name: str | Path, shard: tuple[int, int] | None = None, limit: int | None = None, tag: str | None = None,
               accept_code_change: str | None = None, model=None, tokenizer=None) -> Path:
    """The greedy run of an experiment file, or shard i of n of it (papers i-1, i-1+n, ... of the input files read one
    after another, tag ``<tag>-s<i>of<n>``; ``limit``: the first N papers, tag ``<tag>-smokeN``). A cut run is continued
    by the same command (the batches written stay, a batch written in part is answered again); the same command on a
    complete run does nothing. Returns the run folder."""
    exp = load_experiment(exp_name)
    papers_files = [path("data") / "inputs" / f for f in exp["papers"]]
    papers = read_all(papers_files)
    suffix = "" if limit is None else f"-{default_tag(limit)}"      # default_tag refuses a limit below 1
    papers = take_shard(papers if limit is None else papers[:limit], shard)
    if not papers:
        raise RunConfigError("no papers")
    settings = run_settings(exp, papers_files, len(papers), limit, shard)
    run_dir = new_run_dir(STEP, exp["model"], shard_tag((tag or exp["tag"]) + suffix, shard))
    if finished_with_settings(run_dir, settings, ignore=IDENTITY_KEYS):
        print(f"[{STEP}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, settings, ignore=IDENTITY_KEYS, accept_code_change=accept_code_change)
    if model is None:
        model, tokenizer = load_model(model_spec(exp["model"])["hf_id"])
    settings = {**settings, **model_identity(model, tokenizer)}
    check_settings(run_dir, settings)                       # a run begun with another model or chat template is refused
    view = [method_view(p) for p in papers]
    if not asks_stored_question(exp["model"]):
        print(f"[{STEP}] model {exp['model']}: the stored {INPUTS_MODEL} question is not compared; each paper is asked "
              "in this model's chat template")
    for p in view if asks_stored_question(exp["model"]) else []:
        if open_prompt(tokenizer, p["title"], p["year"]) != p["question"]:
            raise RunConfigError(f"the stored question of paper {p['paper_id']} is not the open question this model's "
                                 "chat template gives for its title and year")
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(exp["file"]),
                   inputs=[file_entry(f) for f in papers_files], expected={"papers": len(papers)})
    append_batches(run_dir / GREEDY_FILE, plan_batches(view, exp["batch_size"]), lambda p: (p["paper_id"],),
                   lambda b, batch: greedy_rows(model, tokenizer, batch, b, exp["max_new_tokens"], exp["batch_size"]),
                   STEP, GREEDY_COLUMNS)
    written = {"papers": count_rows(run_dir / GREEDY_FILE)}
    if written != read_run_card(run_dir)["expected"]:
        raise RunConfigError(f"{run_ref(run_dir)}: rows written {written}, expected {{'papers': {len(papers)}}}")
    card = write_run_card(run_dir, written=written)
    write_text_atomic(run_dir / "README.md", run_readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    compress_jsonl(run_dir / GREEDY_FILE)
    print(json.dumps({"run": str(run_dir), "papers": len(papers)}))
    return run_dir
