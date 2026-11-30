"""Step 3b of gen-select (gen_select/docs/designdoc.md), GPU: for every paper of a complete Step 2 run, ALL its own
distinct candidates, or the top k of a Step 2 rule when ``options`` is a number (question ``lists``: its author lists,
choose one; question ``names``: its people, choose every author), numbered 1..n in a seeded random base order and asked in a few rotations of it (shared_core.authorship.questions.numbered); the greedy
answer is recorded as written, with the option ids it was shown. Nothing is parsed, voted, picked or scored here
(user, 2026-10-31: "record each answer, which order it was, and what that order maps to"; Step 4 reads them), so a
change of the reading rule never needs a new GPU run.

The readout is the greedy answer only, no number probabilities or top tokens (decided with the user, 2026-10-31): a
names answer holds several numbers and a number above 9 spans tokens, so one next-token distribution does not read
it, and the written answer is what Step 4 scores.

``run_choose`` reads the experiment file (every key required and checked), brings the Step 2 run's file here when it
lives on Hugging Face only and checks it (common/group_run.py: complete, the same model, the rule among its rankings
when one is named, its sample run made from the papers file named here), plans every question from the Step 2 run
and the settings alone (``paper_fraction``: every paper, or the same share of every citation bin, ``bin_share``;
a plan with no question is refused; the expected row count is the plan's length), opens the
run folder ``data/runs/choose/<date>_<model>_<tag>/``, sorts the planned questions by prompt length (``by_length``;
``batch_order`` bins: then paper by paper in turns over the citation bins, ``by_bins``) and asks them in batches of
``batch_size`` rows, resumable by batch (shared_core.common.answer_runs.batches), each row checked against results.CHOICE_COLUMNS; then it
completes the run (rows written equal the questions planned) and compresses the file. ``run_choose_many`` runs
several experiment files in one process with the model loaded once (scripts/choose/run.py with --exp given several
times).
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from pathlib import Path

from shared_core.authorship.papers import load_papers
from shared_core.authorship.questions.numbered import question_prompt, rotated, shifts, shuffled
from shared_core.common.answer_runs.batches import append_batches, plan_batches
from shared_core.common.config import ConfigError, path
from shared_core.common.files import compress_jsonl, sha256_file, stored_path
from shared_core.common.runs import (STARTED, RunConfigError, check_settings, experiment_entry, file_entry,
                                     finished_with_settings, new_run_dir, read_run_card, run_ref, write_run_card)
from shared_core.llm.batching import token_ids
from shared_core.llm.generation import generate_batch
from shared_core.llm.loading import IDENTITY_KEYS

from ..common.answer_run import finish_run, model_for_run
from ..common.experiment import load_experiment
from ..common.group_run import check_group_run
from ..group.results import GROUPS_FILE, iter_groups
from .questions import PROMPTS_DIR, QUESTIONS
from .results import CHOICE_COLUMNS, CHOICES_FILE, STEP, run_readme

KEYS = ("description", "step", "model", "tag", "group_run", "question", "prompt", "options", "rule", "papers", "paper_fraction",
        "seed", "n_orders", "batch_order", "batch_size", "max_new_tokens")
BATCH_ORDERS = ("length", "bins")               # by_length alone; by_length then by_bins


def load_choose_experiment(name: str | Path) -> dict:
    """The settings of a choose experiment file: ``question`` one of questions.QUESTIONS, ``options`` and ``rule`` as
    that question allows (its check_options), ``paper_fraction`` null (every paper) or a number above 0 and at most 1,
    ``seed`` an integer >= 0, ``batch_order`` one of BATCH_ORDERS, ``n_orders``, ``batch_size`` and ``max_new_tokens``
    integers >= 1."""
    exp = load_experiment(name, STEP, KEYS, ("n_orders", "batch_size", "max_new_tokens"))
    f = exp["paper_fraction"]
    if f is not None and (isinstance(f, bool) or not isinstance(f, (int, float)) or not 0 < f <= 1):
        raise ConfigError(f"{exp['file'].name}: paper_fraction must be null or above 0 and at most 1, got {f!r}")
    if isinstance(exp["seed"], bool) or not isinstance(exp["seed"], int) or exp["seed"] < 0:
        raise ConfigError(f"{exp['file'].name}: seed must be an integer of at least 0, got {exp['seed']!r}")
    if exp["batch_order"] not in BATCH_ORDERS:
        raise ConfigError(f"{exp['file'].name}: batch_order must be one of {BATCH_ORDERS}, got {exp['batch_order']!r}")
    if exp["question"] not in QUESTIONS:
        raise ConfigError(f"{exp['file'].name}: question must be one of {sorted(QUESTIONS)}, got {exp['question']!r}")
    QUESTIONS[exp["question"]].check_options(exp["options"], exp["rule"], exp["file"].name)
    if exp["prompt"] not in QUESTIONS[exp["question"]].PROMPTS:
        raise ConfigError(f"{exp['file'].name}: prompt must be one of {QUESTIONS[exp['question']].PROMPTS} "
                          f"(the prompts of question {exp['question']}), got {exp['prompt']!r}")
    return exp


def bin_share(papers: list[dict], fraction: float, seed: int) -> set[str]:
    """The same share of every citation bin (a small run, user 2026-11-04): per bin, fraction x its papers rounded half
    up, those first when the bin's papers are sorted by sha256("<seed>|paper|<paper id>") (hashlib: the same papers in
    every process and on resume; "paper" keeps this order apart from the options' order, numbered.shuffled). A bin left
    with no paper is refused. Example: fraction 0.05 of bins of 800, 326 and 122 papers takes 40, 16 and 6."""
    by_bin = defaultdict(list)
    for p in papers:
        by_bin[p["citation_bin"]].append(p["paper_id"])
    out = set()
    for b, ids in by_bin.items():
        n = math.floor(fraction * len(ids) + 0.5)
        if n < 1:
            raise ConfigError(f"paper_fraction {fraction} takes no paper of bin {b} ({len(ids)} papers)")
        out |= set(sorted(ids, key=lambda pid: hashlib.sha256(f"{seed}|paper|{pid}".encode()).hexdigest())[:n])
    return out


def paper_options(exp: dict) -> list[tuple[str, list[dict]]]:
    """Every paper of the Step 2 run, in its order: (paper id, its options in the seeded base order)."""
    q = QUESTIONS[exp["question"]]
    return [(g["paper_id"], shuffled(q.options_of(g, exp["options"], exp["rule"]), exp["seed"], g["paper_id"]))
            for g in iter_groups(exp["group_run"])]


def planned_questions(exp: dict, options: list[tuple[str, list[dict]]]) -> list[tuple[str, list[dict], int, int]]:
    """Every question to ask: (paper id, options in base order, order, shift), in the Step 2 run's paper order, then by
    order; a paper with fewer options than the question needs (lists: 0 or 1; names: 0) gets none."""
    q = QUESTIONS[exp["question"]]
    return [(pid, opts, k, s) for pid, opts in options if len(opts) >= q.MIN_ASKED
            for k, s in enumerate(shifts(len(opts), exp["n_orders"]))]


def by_length(tokenizer, prompt_file: Path, papers: dict, planned: list) -> list[tuple[str, int, int, list, str]]:
    """The planned questions as (paper id, order, shift, shown ids, prompt), sorted by the prompt's token length, longest
    first, ties in plan order. Why: a batch is padded to its longest prompt, and on Step 2 run t07-p08-k20-first30 the
    prompts (Qwen3-32B tokenizer, measured 2026-11-01 with the one-line options) have medians of 1,149 tokens (lists) and 1,056 (names) but
    reach 3,228 and 3,816, so batches cut in paper order would be mostly padding; longest first also puts the largest batch first, so a run that does not fit in memory fails at once,
    not hours in. The order depends only on the plan and the tokenizer (the model's identity is checked on resume),
    so a resumed run cuts the same batches."""
    items = []
    for pid, opts, k, s in planned:
        order = rotated(opts, s)
        prompt = question_prompt(tokenizer, prompt_file, papers[pid]["title"], papers[pid]["year"],
                                 [o["text"] for o in order])
        items.append((pid, k, s, [o["id"] for o in order], prompt))
    lengths = [len(token_ids(tokenizer, it[4])) for it in items]
    return [items[i] for i in sorted(range(len(items)), key=lambda i: (-lengths[i], i))]


def by_bins(items: list, papers: dict) -> list:
    """The length-sorted questions (``by_length``) taken paper by paper in turns over the citation bins: turn 1 the
    first paper of every bin with all its orders, turn 2 the second, ...; within a bin the papers keep their length
    order, and the bins take their turns in the order of their first paper, so the longest prompt stays first (a run
    that does not fit in memory still fails at once). Why (user, 2026-11-04): every bin is in the first turn, and a run
    stopped after t turns holds min(t, its papers) papers of every bin, so the same number of every bin until the
    smallest bin runs out (C-lists-T1-frac05: bin 4097+'s 6 papers, the first 234 questions, about 15 of 86 batches).
    Cost: a batch mixes prompt lengths, so more padding (measured in the designdoc). Example: bins x (papers a, b) and
    y (c) in length order a, b, c give a, c, b: turn 1 x: a, y: c; turn 2 x: b."""
    papers_of, rows = defaultdict(list), defaultdict(list)
    for it in items:
        if it[0] not in rows:
            papers_of[papers[it[0]]["citation_bin"]].append(it[0])
        rows[it[0]].append(it)
    queues = list(papers_of.values())
    return [it for turn in range(max(map(len, queues))) for q in queues if turn < len(q)
            for it in rows[q[turn]]]


def answered_rows(model, tokenizer, max_new_tokens: int, b: int, batch: list) -> list[dict]:
    """The rows of one batch of (paper id, order, shift, shown ids, prompt): the greedy answer of each, as written."""
    answers = generate_batch(model, tokenizer, [it[4] for it in batch], max_new_tokens=max_new_tokens,
                             batch_size=len(batch))
    return [{"paper_id": pid, "order": k, "shift": s, "batch_index": b, "shown": ids, "n_options": len(ids),
             "generated_text": ans.text, "finish_reason": ans.finish_reason, "n_tokens": ans.n_tokens}
            for (pid, k, s, ids, _), ans in zip(batch, answers)]


def run_choose(exp_name: str | Path, tag: str | None = None, accept_code_change: str | None = None, model=None,
               tokenizer=None) -> Path:
    """Step 3b for the experiment file ``exp_name``. ``model``/``tokenizer``: an already loaded model (the tests' tiny
    one); else the experiment's model is loaded. Returns the run folder."""
    return choose_run(exp_name, tag, accept_code_change, model, tokenizer)[0]


def run_choose_many(exp_names: list[str | Path], tag: str | None = None, accept_code_change: str | None = None,
                    model=None, tokenizer=None) -> list[Path]:
    """Step 3b for several experiment files in one process, one after another in the order given, the model loaded
    once: by the first run that is not yet complete, and passed on to the later ones (a job of 2026-11-11's round runs
    several runs, about 2,730 questions each on 10% of the papers; each run alone would queue and load the 65 GB
    model by itself). Before the first run starts, every file's keys and values are read and checked (``load_choose_experiment``), the files must
    name one model and each its own tag (two files of one tag would write one run folder), and ``tag`` (--tag) is
    taken with one file only. A file's Step 2 run, its plan and its settings against a run folder already there are
    checked when its turn comes (``run_choose``'s own checks), so a later file that does not fit stops the process
    there, the earlier runs complete. Each run is a run of ``run_choose``: its own folder, settings, resume and
    completion; a file whose run is complete is passed over without loading the model. Returns the run folders."""
    exps = [load_choose_experiment(name) for name in exp_names]
    if not exps:
        raise ConfigError("no experiment file named")
    if len(exps) > 1 and tag is not None:
        raise ConfigError(f"--tag {tag!r} names one run, {len(exps)} experiment files were given")
    if len({e["model"] for e in exps}) > 1 or len({e["tag"] for e in exps}) < len(exps):
        raise ConfigError(f"the experiment files of one process must name one model and each its own tag, got "
                          f"{[(e['file'].name, e['model'], e['tag']) for e in exps]}")
    run_dirs = []
    for name in exp_names:
        run_dir, model, tokenizer = choose_run(name, tag, accept_code_change, model, tokenizer)
        run_dirs.append(run_dir)
    return run_dirs


def choose_run(exp_name: str | Path, tag: str | None, accept_code_change: str | None, model, tokenizer) -> tuple:
    """One run of Step 3b (``run_choose``): (the run folder, the model, the tokenizer); the last two are those given,
    or those this run loaded, or None when none was given and the run was already complete (nothing loaded)."""
    exp = load_choose_experiment(exp_name)
    q = QUESTIONS[exp["question"]]
    prompt_file = PROMPTS_DIR / exp["prompt"]
    papers_file = path("data").joinpath("inputs", exp["papers"])
    group_dir = check_group_run(exp["group_run"], exp["model"], exp["rule"], papers_file, q.RANKED)
    papers = {p["paper_id"]: p for p in load_papers(papers_file)}
    options = paper_options(exp)
    if exp["paper_fraction"] is not None:
        keep = bin_share(list(papers.values()), exp["paper_fraction"], exp["seed"])
        options = [(pid, opts) for pid, opts in options if pid in keep]
    planned = planned_questions(exp, options)
    if not planned:                                       # an empty expectation would let any run pass as complete
        raise RunConfigError(f"{exp['group_run']}: no paper has the {q.MIN_ASKED}+ options the {q.NAME} question needs")
    run_dir = new_run_dir(STEP, exp["model"], tag or exp["tag"])
    settings = {"model": exp["model"], "group_run": exp["group_run"], "question": exp["question"],
                "batch_order": exp["batch_order"],
                "options": exp["options"], "rule": exp["rule"], "paper_fraction": exp["paper_fraction"],
                "seed": exp["seed"], "n_orders": exp["n_orders"],
                "batch_size": exp["batch_size"], "max_new_tokens": exp["max_new_tokens"],
                "prompt_file": file_entry(prompt_file)["file"], "prompt_sha256": sha256_file(prompt_file),
                "papers_file": file_entry(papers_file)["file"], "papers_sha256": sha256_file(papers_file),
                "n_papers": len(options), "n_papers_asked": len({pid for pid, *_ in planned})}
    if finished_with_settings(run_dir, settings, ignore=IDENTITY_KEYS):
        if (run_dir / CHOICES_FILE).exists():             # stopped between COMPLETE and the compression
            compress_jsonl(run_dir / CHOICES_FILE)
        print(f"[{STEP}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir, model, tokenizer
    check_settings(run_dir, settings, ignore=IDENTITY_KEYS, accept_code_change=accept_code_change)
    write_run_card(run_dir, status=STARTED, settings={**(read_run_card(run_dir) or {}).get("settings", {}), **settings},
                   **experiment_entry(exp["file"]), inputs=[file_entry(papers_file), file_entry(prompt_file),
                   file_entry(stored_path(group_dir / GROUPS_FILE))],
                   expected={STEP: len(planned)}, compressed=True, upstream_runs=[exp["group_run"]])
    model, tokenizer = model_for_run(run_dir, exp["model"], settings, model, tokenizer)
    items = by_length(tokenizer, prompt_file, papers, planned)
    if exp["batch_order"] == "bins":
        items = by_bins(items, papers)
    append_batches(run_dir / CHOICES_FILE, plan_batches(items, exp["batch_size"]), lambda it: (it[0], it[1]),
                   lambda b, batch: answered_rows(model, tokenizer, exp["max_new_tokens"], b, batch),
                   STEP, CHOICE_COLUMNS, row_key=lambda r: (r["paper_id"], r["order"]))
    finish_run(STEP, run_dir, CHOICES_FILE, True, run_readme)
    return run_dir, model, tokenizer
