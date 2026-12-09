"""The evaluate step (docs/designdoc.md), ``run_evaluate``: the one step that reads the gold answers. It joins, per
question (a question's text id gives its runs' rows): the greedy reply (a greedy run, all shards) and its judge
verdict, the text's options (a merge run) and the method's choices (a choose run, all shards), scores every question
(tables.question_row) and sums them up per group (tables.summary). CPU only; can be run again at any time.

Refused: an experiment file with a key missing or unknown; an upstream run missing, partial or not fitting the others
(a choose run that does not hold exactly the merge run's texts with 2 or more options, once per order)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from shared_core.common.config import load_config
from shared_core.common.files import compress_jsonl, iter_jsonl_resume, stored_path, write_jsonl, write_text_atomic
from shared_core.common.runs import (COMPLETE, STARTED, UpstreamError, check_settings, experiment_entry,
                                     finished_with_settings, new_run_dir, run_ref, write_run_card)

from ..choose.pipeline import MIN_ASKED
from ..choose.results import CHOICES_FILE, STEP as CHOOSE
from ..common.answer_run import inputs_dir
from ..common.experiment import load_experiment
from ..common.questions import load_questions, texts
from ..common.upstream import read_rows, shard_runs
from ..judge.results import STEP as JUDGE, load_verdicts
from ..judge.rules import ANSWER, UNSURE
from ..merge.results import STEP as MERGE, load_options
from .results import QUESTIONS_FILE, STEP, SUMMARY_COLUMNS, SUMMARY_FILE, run_readme
from .tables import question_row, summary

KEYS = ("description", "step", "model", "tag", "greedy_tag", "greedy_shards", "greedy_judge_tag", "merge_tag",
        "choose_tag", "choose_shards", "n_boot", "seed")


def load_choices(model: str, tag: str, n_shards: int, asked: set[str]) -> tuple[dict[str, list[dict]], list[Path]]:
    """``{text id: its choose rows}`` of every shard; refused unless the texts are exactly ``asked`` and no (text, order)
    is there twice."""
    runs = shard_runs(CHOOSE, model, tag, n_shards)
    out: dict[str, list[dict]] = {}
    for r in runs:
        if not stored_path(r / CHOICES_FILE).exists():
            raise UpstreamError(f"{run_ref(r)}: no {CHOICES_FILE}(.gz); fetch it from Hugging Face")
        for row in iter_jsonl_resume(r / CHOICES_FILE):
            have = out.setdefault(row["text_id"], [])
            if any(c["order"] == row["order"] for c in have):
                raise UpstreamError(f"text {row['text_id']} order {row['order']} twice in the choose run")
            have.append(row)
    if set(out) != asked:
        raise UpstreamError(f"the choose run holds {len(out)} texts, the merge run asks {len(asked)}: they do not fit")
    return out, runs


def run_evaluate(exp_name: str | Path) -> Path:
    """The evaluate run of an experiment file; the same command on a complete run does nothing."""
    exp = load_experiment(exp_name, STEP, KEYS, ("greedy_shards", "choose_shards", "n_boot"))
    level = float(load_config()["evaluate"]["ci_level"])
    settings = {**{k: exp[k] for k in KEYS if k not in ("description", "step", "tag")}, "ci_level": level}
    run_dir = new_run_dir(STEP, exp["model"], exp["tag"])
    if finished_with_settings(run_dir, settings):
        print(f"[{STEP}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, settings)
    greedy, _, greedy_runs = read_rows("greedy", exp["model"], exp["greedy_tag"], exp["greedy_shards"], "greedy.jsonl",
                                       key=lambda r: r["text_id"])
    greedy = {r["text_id"]: r for r in greedy}
    judge_run = shard_runs(JUDGE, exp["model"], exp["greedy_judge_tag"], 1)[0]
    verdicts = load_verdicts(judge_run)
    merge_run = shard_runs(MERGE, exp["model"], exp["merge_tag"], 1)[0]
    options = load_options(merge_run)
    asked = {t for t, r in options.items() if len(r["options"]) >= MIN_ASKED}
    choices, choose_runs = load_choices(exp["model"], exp["choose_tag"], exp["choose_shards"], asked)
    if set(greedy) != set(options) or set(verdicts) != set(greedy):
        raise UpstreamError("the greedy run, its judge run and the merge run do not hold the same texts")
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(exp["file"]),
                   upstream_runs=[run_ref(r) for r in (*greedy_runs, judge_run, merge_run, *choose_runs)])
    questions = load_questions(inputs_dir())
    text_of = {qid: t["text_id"] for t in texts(questions) for qid in t["qids"]}
    rows = []
    for q in questions:
        tid = text_of[q["qid"]]
        if tid not in greedy:
            continue                                         # a smoke run's texts: the others are not in it
        v = verdicts[tid]
        rows.append(question_row(q, greedy[tid]["text"], v["answers"][0] if v["labels"][0] == ANSWER else None,
                                 v["labels"][0] != UNSURE, options[tid]["options"], choices.get(tid, [])))
    write_jsonl(run_dir / QUESTIONS_FILE, rows)
    table = summary(rows, exp["n_boot"], exp["seed"], level)
    with open(run_dir / SUMMARY_FILE, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(SUMMARY_COLUMNS), lineterminator="\n")
        w.writeheader()
        w.writerows(table)
    card = write_run_card(run_dir, written={STEP: len(rows)})
    write_text_atomic(run_dir / "README.md", run_readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    compress_jsonl(run_dir / QUESTIONS_FILE)
    print(json.dumps({"run": run_ref(run_dir), "questions": len(rows)}))
    return run_dir
