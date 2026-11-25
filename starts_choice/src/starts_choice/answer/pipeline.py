"""The answer step (starts_choice/docs/designdoc.md), ``run_answer``: for each paper of the input file (or of one
shard of it) the two pools (arms.starts, arms.ordinary), each cut to its first k candidates for every k of
``prefix_ks``; the distinct answers of every pool and of the stored greedy answer with their forward scores; one choice
question per pool whose size is in ``choice_ks``. The arms see only the gold-free view of a paper; no answer is scored
against the true authors here. Writes data/runs/answer/<date>_<model>_<tag>[-s<i>of<n>]/ through
shared_core.common.runs. The logic of experimental/scripts/routes/run.py for the two arms kept, unchanged in the rows
it writes.

Refused: an experiment file with a key missing or unknown or a value out of range; an input row of another part than
the experiment's, without a field, or twice; a stored question that is not the open question the model is asked here;
on the test part, ``--limit``, and a second run of papers a complete run of another name already answered
(``check_test_part``); a run folder holding other settings.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from shared_core.common.config import ConfigError, check_keys, model_spec, path, runs_dir
from shared_core.common.files import compress_jsonl, sha256_file, write_jsonl, write_text_atomic
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, check_settings, default_tag, experiment_entry,
                                     file_entry, finished_with_settings, new_run_dir, read_run_card, run_id, run_ref,
                                     write_run_card)
from shared_core.common.shards import shard_card, take_shard
from shared_core.llm.loading import IDENTITY_KEYS, load_model, model_identity
from shared_core.prompt import open_prompt

from . import arms
from .choice import LETTERS, choose
from .cohort import method_view, read_papers
from .results import (ANSWERS_FILE, CANDIDATES_FILE, CHOICES_FILE, GREEDY, ORDINARY, STARTS, STEP, pool_label, run_readme,
                      shard_tag)
from .selectors import choice_items, distinct, forward_scores

FOLDER = Path(__file__).resolve().parents[3]                 # starts_choice/
EXPERIMENTS_DIR = FOLDER / "config" / "experiments"
COUNTS = ("n_ordinary", "n_starts", "max_new_tokens", "choice_orders", "choice_max_options", "batch_size")
METHOD_KEYS = ("model", *COUNTS, "seed", "choice_template", "prefix_ks", "choice_ks")   # what the rows depend on
KEYS = ("description", "step", "part", "tag", "papers", *METHOD_KEYS)
TUNE_PART, TEST_PART = "tune", "test"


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
    if exp["part"] not in (TUNE_PART, TEST_PART):
        raise ConfigError(f"{file.name}: part is {exp['part']!r}; it is {TUNE_PART!r} or {TEST_PART!r}")
    whole = lambda v: isinstance(v, int) and not isinstance(v, bool)                    # noqa: E731
    for k in COUNTS:
        if not whole(exp[k]) or exp[k] < 1:
            raise ConfigError(f"{file.name}: {k} must be a whole number, at least 1")
    if not whole(exp["seed"]):
        raise ConfigError(f"{file.name}: seed must be a whole number")
    if not 2 <= exp["choice_max_options"] <= len(LETTERS):
        raise ConfigError(f"{file.name}: choice_max_options is 2 to {len(LETTERS)} (one letter per option)")
    largest = min(exp["n_ordinary"], exp["n_starts"])
    ks = exp["prefix_ks"]
    if not (isinstance(ks, list) and ks and all(whole(k) and 1 <= k <= largest for k in ks) and len(set(ks)) == len(ks)):
        raise ConfigError(f"{file.name}: prefix_ks must be different pool sizes from 1 to {largest} (the smaller pool)")
    if not (isinstance(exp["choice_ks"], list) and set(exp["choice_ks"]) <= set(ks)):
        raise ConfigError(f"{file.name}: choice_ks must be pool sizes of prefix_ks {ks}")
    for k in ("description", "tag", "papers", "choice_template"):
        if not isinstance(exp[k], str) or not exp[k].strip():
            raise ConfigError(f"{file.name}: {k} must be non-empty text")
    model_spec(exp["model"])                                   # a key of models.yaml, else ConfigError
    return {**exp, "file": file}


def check_test_part(name: str, settings: dict) -> None:
    """Refuses a test-part run when a complete answer run of another name already answered papers of the same input
    file on the test part: the test part is answered once (designdoc.md). Only another shard of the same sharding (the
    same n, another i) holds other papers and may stand beside this run."""
    if settings["part"] != TEST_PART:
        return
    mine = settings["shard"]
    for d in sorted(p for p in runs_dir(STEP).glob("*") if p.is_dir() and p.name != name):
        card = read_run_card(d) or {}
        s = card.get("settings") or {}
        if card.get("status") != COMPLETE or s.get("part") != TEST_PART or s.get("papers_sha256") != settings["papers_sha256"]:
            continue
        theirs = s.get("shard")
        if not (mine and theirs and mine["n"] == theirs["n"] and mine["k"] != theirs["k"]):
            raise RunConfigError(f"{run_ref(d)} already answered these test papers (shard {theirs}): the test part is "
                                 "answered once")


def prefix_pools(got: dict[str, dict[str, dict]], prefix_ks: list[int]) -> dict[str, dict[str, dict]]:
    """Each pool cut to its first k candidates for every k of prefix_ks (ordinary: the first k samples; starts: the k
    most likely starts), labelled ``<arm>@<k>``."""
    out = {}
    for arm, by_paper in got.items():
        for k in prefix_ks:
            if any(len(v["candidates"]) < k for v in by_paper.values()):
                raise RunConfigError(f"the {arm} pool has fewer than {k} candidates for some paper")
            out[pool_label(arm, k)] = {pid: {"overhead_tokens": v["overhead_tokens"], "candidates": v["candidates"][:k]}
                                       for pid, v in by_paper.items()}
    return out


def pool_rows(view: list[dict], got: dict[str, dict[str, dict]], exp: dict) -> tuple[list, list, list, list]:
    """``(candidate rows, answer rows without their forward scores, choice items, each item's (paper, pool))`` of the
    pools ``got`` ({pool label: {paper: pool}}): per paper the greedy reference's distinct answer, then every pool in
    label order with its candidates, its distinct answers and, when its size is in choice_ks, its choice question."""
    candidates, answers, items, item_of = [], [], [], []
    for p in view:
        pid = p["paper_id"]
        greedy = {"arm": GREEDY, "text": p["greedy_text"], "finish_reason": p["greedy_finish"]}
        for label in (GREEDY, *sorted(got)):
            pool = None if label == GREEDY else got[label][pid]
            cands = [greedy] if pool is None else pool["candidates"]
            overhead = 0 if pool is None else pool["overhead_tokens"]
            if pool is not None:
                candidates += [{"paper_id": pid, "candidate": j, **c, "arm": label, "overhead_tokens": overhead}
                               for j, c in enumerate(cands)]
            ds = distinct(cands)
            answers += [{"paper_id": pid, "arm": label, "answer": k, **d, "overhead_tokens": overhead} for k, d in enumerate(ds)]
            asked = pool is not None and len(cands) in exp["choice_ks"]
            item = choice_items(p, label, ds, exp["choice_max_options"]) if asked else None
            if item is not None:
                items.append(item)
                item_of.append((pid, label))
    return candidates, answers, items, item_of


def run_settings(exp: dict, papers_file: Path, n_papers: int, limit: int | None, shard: tuple[int, int] | None) -> dict:
    """The settings an answer run records (all but the model identity, known once the model is loaded)."""
    return {"part": exp["part"], **{k: exp[k] for k in METHOD_KEYS}, "papers_file": file_entry(papers_file)["file"],
            "papers_sha256": sha256_file(papers_file), "limit": limit, "shard": shard_card(shard), "n_papers": n_papers}


def run_answer(exp_name: str | Path, shard: tuple[int, int] | None = None, limit: int | None = None,
               tag: str | None = None, model=None, tokenizer=None) -> Path:
    """The answer run of an experiment file, or shard i of n of it (papers i-1, i-1+n, ... of the input file, tag
    ``<tag>-s<i>of<n>``); the same command on a complete run does nothing. Returns the run folder."""
    exp = load_experiment(exp_name)
    if exp["part"] == TEST_PART and limit is not None:
        raise ConfigError(f"{exp['file'].name}: the test part takes no --limit (every test paper is answered)")
    papers_file = path("data") / "inputs" / exp["papers"]
    papers = read_papers(papers_file, exp["part"])
    suffix = "" if limit is None else f"-{default_tag(limit)}"      # default_tag refuses a limit below 1
    papers = take_shard(papers if limit is None else papers[:limit], shard)
    if not papers:
        raise RunConfigError("no papers")
    run_tag = shard_tag((tag or exp["tag"]) + suffix, shard)
    settings = run_settings(exp, papers_file, len(papers), limit, shard)
    check_test_part(run_id(exp["model"], run_tag), settings)
    run_dir = new_run_dir(STEP, exp["model"], run_tag)
    if finished_with_settings(run_dir, settings, ignore=IDENTITY_KEYS):
        print(f"[{STEP}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, settings, ignore=IDENTITY_KEYS)
    if model is None:
        model, tokenizer = load_model(model_spec(exp["model"])["hf_id"])
    settings = {**settings, **model_identity(model, tokenizer)}
    check_settings(run_dir, settings)
    view = [method_view(p) for p in papers]
    for p in view:                              # the pools answer the question the stored greedy answer answered
        if open_prompt(tokenizer, p["title"], p["year"]) != p["question"]:
            raise RunConfigError(f"{papers_file.name}: the stored question of paper {p['paper_id']} is not the open "
                                 "question this model's chat template gives for its title and year")
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(exp["file"]), inputs=[file_entry(papers_file)])
    by_id = {p["paper_id"]: p for p in view}
    base = {ORDINARY: arms.ordinary(tokenizer, view, exp["n_ordinary"]),
            STARTS: arms.starts(model, tokenizer, view, exp["n_starts"], exp["max_new_tokens"], exp["batch_size"])}
    generated = {arm: sum(c["prompt_tokens"] + c["new_tokens"] for v in by_paper.values() for c in v["candidates"])
                 + sum(v["overhead_tokens"] for v in by_paper.values()) for arm, by_paper in base.items()}
    got = prefix_pools(base, exp["prefix_ks"])
    candidates, answers, items, item_of = pool_rows(view, got, exp)
    unique = sorted({(r["paper_id"], r["text"]) for r in answers})       # nested pools share texts: each scored once
    scored = dict(zip(unique, forward_scores(model, tokenizer, by_id, unique, exp["batch_size"])))
    for r in answers:
        r.update(scored[(r["paper_id"], r["text"])])
    chosen = choose(model, tokenizer, exp["choice_template"], items, exp["choice_orders"], exp["batch_size"], exp["seed"])
    choices = [{"paper_id": pid, "arm": label, "answer_index": it["answer_index"], **c}
               for (pid, label), it, c in zip(item_of, items, chosen)]

    expected = len(papers) * len(base) * sum(exp["prefix_ks"])
    if len(candidates) != expected:
        raise RunConfigError(f"{len(candidates)} candidate rows built, {expected} expected (papers x arms x pool sizes)")
    for name, rows in ((CANDIDATES_FILE, candidates), (ANSWERS_FILE, answers), (CHOICES_FILE, choices)):
        compress_jsonl(write_jsonl(run_dir / name, rows))
    tokens = {label: sum(c["prompt_tokens"] + c["new_tokens"] for c in candidates if c["arm"] == label)
              + sum(got[label][pid]["overhead_tokens"] for pid in by_id) for label in sorted(got)}
    card = write_run_card(run_dir, written={"papers": len(papers), "candidates": len(candidates), "answers": len(answers),
                                            "choices": len(choices), "arm_tokens": tokens, "pool_tokens_generated": generated,
                                            "forward_scorings": len(unique)})
    write_text_atomic(run_dir / "README.md", run_readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    print(json.dumps({"run": str(run_dir), "papers": len(papers), "candidates": len(candidates), "arm_tokens": tokens}))
    return run_dir
