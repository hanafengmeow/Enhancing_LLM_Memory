"""The choose step (starts_choice/docs/designdoc.md), ``run_choose``: for each paper of the input files (or of one
shard of them) one question over all the paper's options of the complete options run, in up to ``n_orders`` orders
(questions.py); the answers as written and their tokens' log probabilities. The options run is the one complete run
tagged ``options_tag`` of the step ``options_step``, and the step decides the question: a lists run (one author list
an option) is asked the numbered question, whose positions are also read out; a people run (one name spelling an
option) is asked the names question (the names on one line, the model writes names; the user, 2026-12-09). Which options a paper has is decided there: this step shows every option of
the run it is given (the user, 2026-12-08: feeding back a part later changes the options run, not this code). The
model is given the paper's title and year and the options' texts only: no true author. Nothing is parsed, picked or
scored here. Writes data/runs/choose/<date>_<model>_<tag>[-s<i>of<n>]/ through shared_core.common.runs; the same
command on a complete run does nothing.

Refused: an experiment file with a key missing or unknown or a value out of range, a key its question does not read
(second_digits, first_words for a people run), or a prompt without its question's placeholder (questions.check_prompt);
no complete options run of the tag, or two; an options run of other input files (sha256) or other papers than the
ones read here; a word of ``first_words`` that is not one token; a run folder holding other settings.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from shared_core.common.config import ConfigError, check_keys, model_spec, path
from shared_core.common.files import compress_jsonl, sha256_file, write_jsonl, write_text_atomic
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, check_settings, default_tag,
                                     experiment_entry, file_entry, finished_with_settings, new_run_dir, run_ref, write_run_card)
from shared_core.common.shards import shard_card, take_shard
from shared_core.llm.loading import IDENTITY_KEYS, load_model, model_identity

from ..answer.cohort import method_view
from ..answer.results import load_inputs
from ..common.tagged_runs import shard_tag
from ..common.upstream import check_options_run
from ..lists import results as lists_results
from ..people import results as people_results
from .names import ask_names
from .questions import FORM_KEYS, SECOND_DIGITS, ask, check_prompt, planned, prompt_file
from .results import OPTION_STEPS, QUESTIONS_FILE, STEP, recorded, run_readme

FOLDER = Path(__file__).resolve().parents[3]                 # starts_choice/
EXPERIMENTS_DIR = FOLDER / "config" / "experiments"
COUNTS = ("n_orders", "answer_max_new_tokens", "batch_size")
METHOD_KEYS = ("model", "options_step", "options_tag", "prompt", "n_orders", "answer_max_new_tokens", "second_digits",
               "first_words", "seed", "batch_size")           # what the rows depend on (FORM_KEYS: some by question only)
KEYS = ("description", "step", "tag", "papers", *METHOD_KEYS)
SOURCES = {"lists": lists_results, "people": people_results}   # options_step -> the module that reads its run's options
assert set(SOURCES) == set(OPTION_STEPS)


def load_experiment(name: str | Path) -> dict:
    """Every key of KEYS present and none other (no default in code), each checked; returns them with ``file``."""
    p = Path(name)
    file = p.resolve() if p.is_file() else EXPERIMENTS_DIR / p
    if not file.is_file():
        raise ConfigError(f"no experiment file {name} (nor {file})")
    exp = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    check_keys(exp, KEYS, file.name)
    if exp.get("options_step") not in OPTION_STEPS:
        raise ConfigError(f"{file.name}: options_step is one of {tuple(OPTION_STEPS)}")
    keys = method_keys(exp["options_step"])
    missing = [k for k in ("description", "step", "tag", "papers", *keys) if k not in exp]
    if missing:
        raise ConfigError(f"{file.name}: missing keys {missing} (every key of its question is required)")
    unread = [k for k in METHOD_KEYS if k in exp and k not in keys]
    if unread:
        raise ConfigError(f"{file.name}: {unread} are not read by the question over a {exp['options_step']} run "
                          "(only the numbered question over a lists run reads them)")
    if exp["step"] != STEP:
        raise ConfigError(f"{file.name}: step is {exp['step']!r}, this is the {STEP!r} step")
    for k in COUNTS:
        if not isinstance(exp[k], int) or isinstance(exp[k], bool) or exp[k] < 1:
            raise ConfigError(f"{file.name}: {k} must be a whole number, at least 1")
    if "second_digits" in keys and exp["second_digits"] not in SECOND_DIGITS:
        raise ConfigError(f"{file.name}: second_digits is one of {SECOND_DIGITS}")
    words = exp.get("first_words", [])
    if not (isinstance(words, list) and len(set(words)) == len(words) and all(isinstance(w, str) and w.strip() == w != "" for w in words)):
        raise ConfigError(f"{file.name}: first_words must be a list (it may be empty) of different words without white space "
                          "around them")
    if not isinstance(exp["seed"], int) or isinstance(exp["seed"], bool):
        raise ConfigError(f"{file.name}: seed must be a whole number")
    files = exp["papers"]
    if not (isinstance(files, list) and files and all(isinstance(f, str) and f.strip() for f in files) and len(set(files)) == len(files)):
        raise ConfigError(f"{file.name}: papers must be a list of different file names of data/inputs/")
    for k in ("description", "tag", "options_tag", "prompt"):
        if not isinstance(exp[k], str) or not exp[k].strip():
            raise ConfigError(f"{file.name}: {k} must be non-empty text")
    check_prompt(prompt_file(exp["prompt"]), exp["options_step"])     # a file of config/prompts/ for its question
    model_spec(exp["model"])                                   # a key of models.yaml, else ConfigError
    return {**exp, "file": file}


def method_keys(options_step: str) -> tuple[str, ...]:
    """The keys of METHOD_KEYS the question over an ``options_step`` run reads (questions.FORM_KEYS), in that order."""
    form = set(FORM_KEYS[options_step])
    every_form = {k for keys in FORM_KEYS.values() for k in keys}
    return tuple(k for k in METHOD_KEYS if k not in every_form or k in form)


def run_choose(exp_name: str | Path, shard: tuple[int, int] | None = None, limit: int | None = None,
               tag: str | None = None, model=None, tokenizer=None) -> Path:
    """The choose run of an experiment file, or shard i of n of it (papers i-1, i-1+n, ... of the input files read one
    after another, tag ``<tag>-s<i>of<n>``); ``limit``: only the first N papers (tag ``<tag>-smokeN``). Returns the
    run folder."""
    exp = load_experiment(exp_name)
    papers_files = [path("data") / "inputs" / f for f in exp["papers"]]
    every = [method_view(p) for p in load_inputs(papers_files)]          # the title and the year: no true author
    source, min_asked = SOURCES[exp["options_step"]], OPTION_STEPS[exp["options_step"]]
    options_dir = source.run_of_tag(exp["options_tag"], exp["model"])
    options = source.load_options(options_dir)
    check_options_run(options, run_ref(options_dir), [p["paper_id"] for p in every], [sha256_file(f) for f in papers_files])
    suffix = "" if limit is None else f"-{default_tag(limit)}"            # default_tag refuses a limit below 1
    papers = take_shard(every if limit is None else every[:limit], shard)
    if not papers:
        raise RunConfigError("no papers")
    template = prompt_file(exp["prompt"])
    settings = {**{k: exp[k] for k in method_keys(exp["options_step"])}, "options_run": run_ref(options_dir), "prompt_sha256": sha256_file(template),
                "papers_files": [file_entry(f)["file"] for f in papers_files],
                "papers_sha256": [sha256_file(f) for f in papers_files], "limit": limit, "shard": shard_card(shard),
                "n_papers": len(papers)}
    run_dir = new_run_dir(STEP, exp["model"], shard_tag((tag or exp["tag"]) + suffix, shard))
    if finished_with_settings(run_dir, settings, ignore=IDENTITY_KEYS, recorded_as=recorded):
        print(f"[{STEP}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, settings, ignore=IDENTITY_KEYS, recorded_as=recorded)
    if model is None:
        model, tokenizer = load_model(model_spec(exp["model"])["hf_id"])
    settings = {**settings, **model_identity(model, tokenizer)}
    check_settings(run_dir, settings, recorded_as=recorded)
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(exp["file"]),
                   inputs=[*(file_entry(f) for f in papers_files), file_entry(template)], upstream_runs=[run_ref(options_dir)])
    by_id = {p["paper_id"]: p for p in papers}
    items = planned(options["options"], list(by_id), exp["seed"], exp["n_orders"], min_asked)
    numbered = exp["options_step"] == "lists"
    if numbered:
        questions = ask(model, tokenizer, template, by_id, items, exp["answer_max_new_tokens"], exp["batch_size"],
                        exp["second_digits"], exp["first_words"])
    else:
        questions = ask_names(model, tokenizer, template, by_id, items, exp["answer_max_new_tokens"], exp["batch_size"])
    compress_jsonl(write_jsonl(run_dir / QUESTIONS_FILE, questions))
    asked = {q["paper_id"] for q in questions}
    passes = {"second_position_passes": sum(len(q["second"]) for q in questions)} if numbered else {}
    card = write_run_card(run_dir, written={
        "papers": len(asked), "papers_not_asked": len(papers) - len(asked), "questions": len(questions),
        "prompt_tokens": sum(q["prompt_tokens"] for q in questions), **passes,
        "answers_cut": sum(q["finish_reason"] != "stop" for q in questions)},
        not_asked=f"a paper with fewer than {min_asked} options has no question")
    write_text_atomic(run_dir / "README.md", run_readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    print(json.dumps({"run": str(run_dir), "papers": len(asked), "questions": len(questions)}))
    return run_dir
