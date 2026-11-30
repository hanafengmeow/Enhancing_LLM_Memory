"""The answer step (starts_choice/docs/designdoc.md), ``run_answer``: for each paper of the input files (or of one
shard of them) the pool's candidates (arms.starts or arms.ordinary) with their forward scores; for every menu (the
pool's first k candidates, each k of ``menus``) its distinct author lists (selectors.menu_lists); and for every menu
with two lists or more one numbered question per order (choice.planned, choice.ask): the answer as written and its raw
read-out. The pool sees only the gold-free view of a paper; nothing is parsed, picked or scored against the true
authors here (the user, 2026-11-30: the raw rows first, the reading after them). Writes
data/runs/answer/<date>_<model>_<tag>[-s<i>of<n>]/ through shared_core.common.runs.

Refused: an experiment file with a key missing or unknown or a value out of range; an input row without a field,
twice, or without a true author; a stored question that is not the open question the model is asked here; a paper with
fewer candidates than the pool asks; a run folder holding other settings.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from shared_core.authorship.lists import LIST_RULE
from shared_core.authorship.people import PEOPLE_RULE
from shared_core.common.config import ConfigError, check_keys, model_spec, path
from shared_core.common.files import compress_jsonl, sha256_file, write_jsonl, write_text_atomic
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, check_settings, default_tag, experiment_entry,
                                     file_entry, finished_with_settings, new_run_dir, run_ref, write_run_card)
from shared_core.common.shards import shard_card, take_shard
from shared_core.llm.loading import IDENTITY_KEYS, load_model, model_identity
from shared_core.prompt import open_prompt

from . import arms
from .choice import ask, planned, prompt_file
from .cohort import method_view, read_all
from .results import ARMS, CANDIDATES_FILE, LISTS_FILE, ORDINARY, QUESTIONS_FILE, STARTS, STEP, run_readme, shard_tag
from .selectors import forward_scores, menu_lists

FOLDER = Path(__file__).resolve().parents[3]                 # starts_choice/
EXPERIMENTS_DIR = FOLDER / "config" / "experiments"
COUNTS = ("n_candidates", "max_new_tokens", "n_orders", "answer_max_new_tokens", "batch_size", "question_batch_size")
METHOD_KEYS = ("model", "pool", *COUNTS, "menus", "prompt", "seed")      # what the rows depend on
KEYS = ("description", "step", "tag", "papers", *METHOD_KEYS)


def experiment_file(name: str | Path) -> Path:
    """An experiment file given as a path, or by its name in starts_choice/config/experiments/."""
    p = Path(name)
    if p.is_file():
        return p.resolve()
    if (EXPERIMENTS_DIR / p).is_file():
        return EXPERIMENTS_DIR / p
    raise ConfigError(f"no experiment file {name} (nor {EXPERIMENTS_DIR / p})")


def load_experiment(name: str | Path) -> dict:
    """Every key of KEYS present and none other (no default in code), each checked; returns them with ``file``."""
    file = experiment_file(name)
    exp = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    check_keys(exp, KEYS, file.name)
    missing = [k for k in KEYS if k not in exp]
    if missing:
        raise ConfigError(f"{file.name}: missing keys {missing} (every key is required)")
    if exp["step"] != STEP:
        raise ConfigError(f"{file.name}: step is {exp['step']!r}, this is the {STEP!r} step")
    if exp["pool"] not in ARMS:
        raise ConfigError(f"{file.name}: pool is {exp['pool']!r}; it is one of {ARMS}")
    whole = lambda v: isinstance(v, int) and not isinstance(v, bool)                    # noqa: E731
    for k in COUNTS:
        if not whole(exp[k]) or exp[k] < 1:
            raise ConfigError(f"{file.name}: {k} must be a whole number, at least 1")
    if exp["max_new_tokens"] < 2:
        raise ConfigError(f"{file.name}: max_new_tokens must be at least 2 (a forced start is the first token, the rest is continued)")
    if not whole(exp["seed"]) or exp["seed"] < 0:
        raise ConfigError(f"{file.name}: seed must be a whole number, at least 0")
    ks = exp["menus"]
    if not (isinstance(ks, list) and ks and all(whole(k) and 1 <= k <= exp["n_candidates"] for k in ks) and len(set(ks)) == len(ks)):
        raise ConfigError(f"{file.name}: menus must be different sizes from 1 to n_candidates ({exp['n_candidates']})")
    files = exp["papers"]
    if not (isinstance(files, list) and files and all(isinstance(f, str) and f.strip() for f in files) and len(set(files)) == len(files)):
        raise ConfigError(f"{file.name}: papers must be a list of different file names of data/inputs/")
    for k in ("description", "tag", "prompt"):
        if not isinstance(exp[k], str) or not exp[k].strip():
            raise ConfigError(f"{file.name}: {k} must be non-empty text")
    prompt_file(exp["prompt"])                                 # a file of config/prompts/, else ConfigError
    model_spec(exp["model"])                                   # a key of models.yaml, else ConfigError
    return {**exp, "file": file}


def run_settings(exp: dict, papers_files: list[Path], n_papers: int, limit: int | None, shard: tuple[int, int] | None) -> dict:
    """The settings an answer run records (all but the model identity, known once the model is loaded)."""
    return {**{k: exp[k] for k in METHOD_KEYS}, "prompt_sha256": sha256_file(prompt_file(exp["prompt"])),
            "papers_files": [file_entry(f)["file"] for f in papers_files], "papers_sha256": [sha256_file(f) for f in papers_files],
            "people_rule": PEOPLE_RULE, "list_rule": LIST_RULE, "limit": limit, "shard": shard_card(shard), "n_papers": n_papers}


def candidate_rows(pool: dict[str, dict], scored: dict[tuple[str, str], dict]) -> list[dict]:
    """The rows of candidates.jsonl (results.CANDIDATE_COLUMNS) of a pool ``{paper: {"overhead_tokens", "candidates"}}``,
    each with the forward score of its text (``scored``: {(paper, text): the score})."""
    return [{"paper_id": pid, "pool": c["pool"], "candidate": j, "text": c["text"], "finish_reason": c["finish_reason"],
             "prompt_tokens": c["prompt_tokens"], "new_tokens": c["new_tokens"], "start": c["start"],
             "sample_index": c["sample_index"], "token_ids": c["token_ids"], "overhead_tokens": v["overhead_tokens"],
             **scored[(pid, c["text"])]}
            for pid, v in pool.items() for j, c in enumerate(v["candidates"])]


def list_rows(pool_name: str, pool: dict[str, dict], menus: list[int]) -> list[dict]:
    """The rows of lists.jsonl (results.LIST_COLUMNS): per paper and menu its distinct lists."""
    return [{"paper_id": pid, "pool": pool_name, "k": k, **lst}
            for pid, v in pool.items() for k in menus for lst in menu_lists(v["candidates"], k)]


def run_answer(exp_name: str | Path, shard: tuple[int, int] | None = None, limit: int | None = None,
               tag: str | None = None, model=None, tokenizer=None) -> Path:
    """The answer run of an experiment file, or shard i of n of it (papers i-1, i-1+n, ... of the input files read one
    after another, tag ``<tag>-s<i>of<n>``); the same command on a complete run does nothing. Returns the run folder."""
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
    check_settings(run_dir, settings, ignore=IDENTITY_KEYS)
    if model is None:
        model, tokenizer = load_model(model_spec(exp["model"])["hf_id"])
    settings = {**settings, **model_identity(model, tokenizer)}
    check_settings(run_dir, settings)
    view = [method_view(p) for p in papers]
    for p in view:                              # the pool answers the question the stored greedy answer answered
        if open_prompt(tokenizer, p["title"], p["year"]) != p["question"]:
            raise RunConfigError(f"the stored question of paper {p['paper_id']} is not the open question this model's "
                                 "chat template gives for its title and year")
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(exp["file"]),
                   inputs=[*(file_entry(f) for f in papers_files), file_entry(prompt_file(exp["prompt"]))])
    by_id = {p["paper_id"]: p for p in view}
    n = exp["n_candidates"]
    pool = arms.ordinary(tokenizer, view, n) if exp["pool"] == ORDINARY else \
        arms.starts(model, tokenizer, view, n, exp["max_new_tokens"], exp["batch_size"])
    short = [pid for pid, v in pool.items() if len(v["candidates"]) != n]
    if short:
        raise RunConfigError(f"{len(short)} papers do not have {n} candidates in the {exp['pool']} pool (the first: {short[0]})")
    unique = sorted({(pid, c["text"]) for pid, v in pool.items() for c in v["candidates"]})      # each text scored once
    scored = dict(zip(unique, forward_scores(model, tokenizer, by_id, unique, exp["batch_size"])))
    candidates = candidate_rows(pool, scored)
    compress_jsonl(write_jsonl(run_dir / CANDIDATES_FILE, candidates))
    lists = list_rows(exp["pool"], pool, exp["menus"])
    compress_jsonl(write_jsonl(run_dir / LISTS_FILE, lists))
    items = planned(lists, exp["seed"], exp["n_orders"])
    questions = ask(model, tokenizer, prompt_file(exp["prompt"]), by_id, items, exp["answer_max_new_tokens"],
                    exp["question_batch_size"])
    compress_jsonl(write_jsonl(run_dir / QUESTIONS_FILE, questions))
    tokens = sum(c["prompt_tokens"] + c["new_tokens"] for c in candidates) + sum(v["overhead_tokens"] for v in pool.values())
    card = write_run_card(run_dir, written={
        "papers": len(papers), "candidates": len(candidates), "lists": len(lists), "questions": len(questions),
        "menus_asked": len({(q["paper_id"], q["k"]) for q in questions}), "pool_tokens": tokens,
        "forward_scorings": len(unique), "question_prompt_tokens": sum(q["prompt_tokens"] for q in questions)})
    write_text_atomic(run_dir / "README.md", run_readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    print(json.dumps({"run": str(run_dir), "papers": len(papers), "candidates": len(candidates), "lists": len(lists),
                      "questions": len(questions)}))
    return run_dir
