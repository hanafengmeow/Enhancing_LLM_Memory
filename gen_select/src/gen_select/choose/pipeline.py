"""Step 3b of gen-select (gen_select/docs/designdoc.md), GPU: for every paper of a complete Step 2 run, ALL its own
distinct candidates (question ``lists``: its author lists, choose one; question ``names``: its people, choose every
author), numbered 1..n, asked in a few rotations of the base order (numbered.py); the greedy answer only is recorded
and read for numbers (questions/<question>.parse); then each paper's votes and pick (the majority of its orders).
Nothing is scored here (Step 4).

The readout is the greedy answer only, no number probabilities or top tokens (decided with the user, 2026-11-01): a
names answer holds several numbers and a number above 9 may span tokens, so one next-token distribution does not read
it, and the written answer is what Step 4 scores.

``run_choose`` reads the experiment file (every key required and checked), brings the Step 2 run's file here when it
lives on Hugging Face only and checks it (common/group_run.py: complete, the same model, the rule among its rankings
when one is named, its sample run made from the papers file named here), plans every paper's options and orders
from the Step 2 run alone (a plan with no question is refused), opens the run folder
``data/runs/choose/<date>_<model>_<tag>/`` and asks the questions in batches of ``batch_size`` rows, resumable by batch
(common/batches.py), each row checked against results.CHOICE_COLUMNS; then it writes picks.jsonl (one row per paper,
through a temporary file), completes the run (rows written equal the orders planned) and compresses both files last.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from shared_core.authorship.papers import load_papers
from shared_core.common.config import ConfigError, path
from shared_core.common.files import compress_jsonl, iter_jsonl_resume, jsonl_line, sha256_file, stored_path, temp_file_for
from shared_core.common.runs import (STARTED, RunConfigError, check_settings, experiment_entry, file_entry,
                                     finished_with_settings, new_run_dir, read_run_card, run_ref, write_run_card)
from shared_core.llm.generation import generate_batch
from shared_core.llm.loading import IDENTITY_KEYS

from ..common.answer_run import finish_run, model_for_run
from ..common.batches import append_batches, plan_batches
from ..common.experiment import load_experiment
from ..common.group_run import check_group_run
from ..common.rows import check_row
from ..group.results import GROUPS_FILE, iter_groups
from .numbered import question_prompt, rotated, shifts, tally
from .questions import QUESTIONS
from .results import CHOICE_COLUMNS, CHOICES_FILE, PICK_COLUMNS, PICKS_FILE, STEP, run_readme

KEYS = ("description", "step", "model", "tag", "group_run", "question", "options", "rule", "papers", "n_orders",
        "batch_size", "max_new_tokens")


def load_choose_experiment(name: str | Path) -> dict:
    """The settings of a choose experiment file: ``question`` one of questions.QUESTIONS, ``options`` and ``rule`` as
    that question allows (its check_options), ``n_orders``, ``batch_size`` and ``max_new_tokens`` integers >= 1."""
    exp = load_experiment(name, STEP, KEYS, ("n_orders", "batch_size", "max_new_tokens"))
    if exp["question"] not in QUESTIONS:
        raise ConfigError(f"{exp['file'].name}: question must be one of {sorted(QUESTIONS)}, got {exp['question']!r}")
    QUESTIONS[exp["question"]].check_options(exp["options"], exp["rule"], exp["file"].name)
    return exp


def paper_options(exp: dict) -> list[tuple[str, int, list[dict]]]:
    """Every paper of the Step 2 run, in its order: (paper id, its number of candidates, its options in base order)."""
    q = QUESTIONS[exp["question"]]
    return [(g["paper_id"], q.n_candidates(g), q.options_of(g, exp["options"], exp["rule"]))
            for g in iter_groups(exp["group_run"])]


def planned_orders(exp: dict, options: list[tuple[str, int, list[dict]]]) -> list[tuple[str, list[dict], int, int]]:
    """Every question to ask, in the Step 2 run's paper order, then by order: (paper id, options, order, shift)."""
    q = QUESTIONS[exp["question"]]
    return [(pid, opts, k, s) for pid, _, opts in options if len(opts) >= q.MIN_ASKED
            for k, s in enumerate(shifts(len(opts), exp["n_orders"]))]


def answered_rows(model, tokenizer, papers: dict, question: str, max_new_tokens: int, b: int, batch: list) -> list[dict]:
    """The rows of one batch of (paper id, options, order, shift): the greedy answer of each and the numbers read."""
    q = QUESTIONS[question]
    shown, prompts = [], []
    for pid, opts, _, s in batch:
        order = rotated(opts, s)
        shown.append([o["id"] for o in order])
        prompts.append(question_prompt(tokenizer, q.PROMPT_FILE, papers[pid]["title"], papers[pid]["year"],
                                       [o["text"] for o in order]))
    answers = generate_batch(model, tokenizer, prompts, max_new_tokens=max_new_tokens, batch_size=len(prompts))
    rows = []
    for (pid, opts, k, s), ids, ans in zip(batch, shown, answers):
        numbers, outside = q.parse(ans.text, len(opts))
        rows.append({"paper_id": pid, "order": k, "shift": s, "batch_index": b, "shown": ids,
                     "generated_text": ans.text, "finish_reason": ans.finish_reason, "numbers": numbers,
                     "chosen": None if numbers is None else [ids[x - 1] for x in numbers], "out_of_range": outside})
    return rows


def pick_row(question: str, n_orders: int, pid: str, n_candidates: int, opts: list[dict], rows: list[dict]) -> dict:
    """One row of picks.jsonl: the paper's votes over its orders and its pick (questions/<question>.pick)."""
    q = QUESTIONS[question]
    ids = [o["id"] for o in opts]
    row = {"paper_id": pid, "n_candidates": n_candidates, "options": ids}
    if len(opts) < q.MIN_ASKED:
        pick, by = q.unasked(ids)
        return {**row, "asked": False, "n_orders": 0, "unparsed": 0, "votes": None, "pick": pick, "pick_by": by}
    n_asked = len(shifts(len(ids), n_orders))
    votes, majority = tally(ids, rows, n_asked)
    pick, by = q.pick(ids, majority)
    return {**row, "asked": True, "n_orders": n_asked, "unparsed": sum(r["numbers"] is None for r in rows),
            "votes": votes, "pick": pick, "pick_by": by}


def write_picks(run_dir: Path, exp: dict, options: list[tuple[str, int, list[dict]]]) -> int:
    """picks.jsonl from the run's answered orders, one row per paper; returns the rows written."""
    rows = defaultdict(list)
    for r in iter_jsonl_resume(run_dir / CHOICES_FILE):
        rows[r["paper_id"]].append(r)
    out, tmp = run_dir / PICKS_FILE, temp_file_for(run_dir / PICKS_FILE)
    with open(tmp, "w", encoding="utf-8") as f:
        for pid, n, opts in options:
            line = pick_row(exp["question"], exp["n_orders"], pid, n, opts, rows.get(pid, []))
            f.write(jsonl_line(check_row(line, PICK_COLUMNS, f"{PICKS_FILE} ({STEP})")))
    tmp.replace(out)
    return len(options)


def run_choose(exp_name: str | Path, tag: str | None = None, accept_code_change: str | None = None, model=None,
               tokenizer=None) -> Path:
    """Step 3b for the experiment file ``exp_name``. ``model``/``tokenizer``: an already loaded model (the tests' tiny
    one); else the experiment's model is loaded. Returns the run folder."""
    exp = load_choose_experiment(exp_name)
    q = QUESTIONS[exp["question"]]
    papers_file = path("data").joinpath("inputs", exp["papers"])
    group_dir = check_group_run(exp["group_run"], exp["model"], exp["rule"], papers_file)
    options = paper_options(exp)
    items = planned_orders(exp, options)
    if not items:                                         # an empty expectation would let any run pass as complete
        raise RunConfigError(f"{exp['group_run']}: no paper has the {q.MIN_ASKED}+ options the {q.NAME} question needs")
    run_dir = new_run_dir(STEP, exp["model"], tag or exp["tag"])
    settings = {"model": exp["model"], "group_run": exp["group_run"], "question": exp["question"],
                "options": exp["options"], "rule": exp["rule"], "n_orders": exp["n_orders"],
                "batch_size": exp["batch_size"], "max_new_tokens": exp["max_new_tokens"],
                "prompt_file": file_entry(q.PROMPT_FILE)["file"], "prompt_sha256": sha256_file(q.PROMPT_FILE),
                "papers_file": file_entry(papers_file)["file"], "papers_sha256": sha256_file(papers_file),
                "n_papers": len(options)}
    if finished_with_settings(run_dir, settings, ignore=IDENTITY_KEYS):
        for name in (PICKS_FILE, CHOICES_FILE):           # stopped between COMPLETE and the compression
            if (run_dir / name).exists():
                compress_jsonl(run_dir / name)
        print(f"[{STEP}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, settings, ignore=IDENTITY_KEYS, accept_code_change=accept_code_change)
    write_run_card(run_dir, status=STARTED, settings={**(read_run_card(run_dir) or {}).get("settings", {}), **settings},
                   **experiment_entry(exp["file"]), inputs=[file_entry(papers_file), file_entry(q.PROMPT_FILE),
                   file_entry(stored_path(group_dir / GROUPS_FILE))],
                   expected={STEP: len(items)}, compressed=True, upstream_runs=[exp["group_run"]])
    model, tokenizer = model_for_run(run_dir, exp["model"], settings, model, tokenizer)
    papers = {p["paper_id"]: p for p in load_papers(papers_file)}
    append_batches(run_dir / CHOICES_FILE, plan_batches(items, exp["batch_size"]), lambda it: (it[0], it[2]),
                   lambda b, batch: answered_rows(model, tokenizer, papers, exp["question"], exp["max_new_tokens"],
                                                  b, batch),
                   STEP, CHOICE_COLUMNS, row_key=lambda r: (r["paper_id"], r["order"]))
    write_picks(run_dir, exp, options)
    finish_run(STEP, run_dir, CHOICES_FILE, True, run_readme)
    compress_jsonl(run_dir / PICKS_FILE)
    return run_dir
