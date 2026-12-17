"""The evaluate step (docs/designdoc.md), ``run_evaluate``: the one step that reads the gold answers. It joins, per
question (a question's text id gives its runs' rows): the greedy reply (a greedy run, all shards) and its judge
verdict, the answer run's candidates (candidate 0, the forward scores), the text's options (a merge run) and the method's choices (a choose run, all shards), scores every question
(tables.question_row) and sums them up per group (tables.summary). CPU only; can be run again at any time.

The method is a choose run (``choose_tag``, ``choose_shards``) or a select run (``select_run``: its reference; design
7.3): one pick per PopQA question, over the pool of this evaluate's merge run. Then only the PopQA questions of the
scored texts are scored, each row also holds method_guessed and its transition from the direct answer
(tables.transition), and transitions.csv is written; a choose-based run is written exactly as before.

Refused: an experiment file with a key missing or unknown; an upstream run missing, partial or not fitting the others:
a judge run that did not judge this greedy run; a merge run not built from this answer run; choose shards whose settings differ or that were asked over another
merge run or model; a choose run that does not hold exactly the merge run's texts with 2 or more options, once per
order; runs that do not hold the same texts; an experiment file naming both a choose and a select run, or neither; a
select run of another model or pool, missing a PopQA question of the scored texts or holding another, or whose pick is
not an option of its text."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml
from shared_core.common.config import load_config
from shared_core.common.files import iter_jsonl_resume, stored_path, write_jsonl
from shared_core.common.runs import (STARTED, UpstreamError, check_settings, experiment_entry, finished_with_settings,
                                     new_run_dir, read_run_card, run_ref, write_run_card)

from ..choose.pipeline import MIN_ASKED
from ..choose.results import CHOICES_FILE, STEP as CHOOSE
from ..common.answer_run import complete_cpu_run, inputs_dir, scope_field, scope_of, scope_questions
from ..common.experiment import experiment_file, load_experiment
from ..common.questions import DISAMB, POPQA, load_questions, texts
from ..common.upstream import check_agree, read_rows, shard_runs
from ..judge.results import STEP as JUDGE, load_verdicts
from ..judge.rules import ANSWER, UNSURE
from ..merge.results import STEP as MERGE, load_options
from ..select.results import load_predictions
from .method import select_answers
from .results import (COUNTS_COLUMNS, COUNTS_FILE, POSITIONS_COLUMNS, POSITIONS_FILE, QUESTIONS_FILE, STEP,
                      SUMMARY_COLUMNS, SUMMARY_FILE, TRANSITIONS_COLUMNS, TRANSITIONS_FILE, run_readme)
from .tables import counts, positions, question_row, summary, transition, transitions

KEYS = ("description", "step", "model", "tag", "greedy_tag", "greedy_shards", "greedy_judge_tag", "answer_tag",
        "answer_shards", "merge_tag", "choose_tag", "choose_shards", "n_boot", "seed")
SELECT_KEYS = tuple(k for k in KEYS if k not in ("choose_tag", "choose_shards")) + ("select_run",)


def _keys(exp_name: str | Path) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The keys and positive integers of the file: a select run as the method when it names ``select_run``."""
    named = yaml.safe_load(experiment_file(exp_name).read_text(encoding="utf-8")) or {}
    if "select_run" in named:
        return SELECT_KEYS, ("greedy_shards", "n_boot")
    return KEYS, ("greedy_shards", "choose_shards", "n_boot")


def load_selection(ref: str, model: str, merge_run: Path, want: dict[str, str]) -> dict[str, dict]:
    """``{qid: prediction}`` of the select run ``ref``; refused unless it is of ``model``, over ``merge_run``'s pool,
    and holds exactly the PopQA questions ``want`` ({qid: text id}) with their text ids."""
    got = load_predictions(ref)
    s = got["settings"]
    if s.get("model") != model or s.get("pool") != run_ref(merge_run):
        raise UpstreamError(f"the select run {ref} picked from pool {s.get('pool')} ({s.get('model')}), not "
                            f"{run_ref(merge_run)} ({model})")
    rows = got["rows"]
    if set(rows) != set(want) or any(rows[q]["text_id"] != t for q, t in want.items()):
        raise UpstreamError(f"the select run {ref} holds {len(rows)} PopQA questions, the scored texts {len(want)}: "
                            "they do not fit")
    return rows


def load_choices(model: str, tag: str, n_shards: int, asked: set[str], merge_tag: str) -> tuple[dict[str, list[dict]], list[Path]]:
    """``{text id: its choose rows}`` of every shard; refused unless the shards share their settings (orders, seed,
    prompt, model), were asked over the merge run ``merge_tag``, hold exactly the texts ``asked`` and no (text, order)
    twice."""
    runs = shard_runs(CHOOSE, model, tag, n_shards)
    s = check_agree(runs, f"{CHOOSE}/{tag}")
    if s["merge_tag"] != merge_tag or s["model"] != model:
        raise UpstreamError(f"the choose run {tag} was asked over merge run {s['merge_tag']} ({s['model']}), not {merge_tag} ({model})")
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
    keys, positive = _keys(exp_name)
    exp = load_experiment(exp_name, STEP, keys, positive)
    level = float(load_config()["evaluate"]["ci_level"])
    settings = {**{k: exp[k] for k in keys if k not in ("description", "step", "tag")}, "ci_level": level}
    run_dir = new_run_dir(STEP, exp["model"], exp["tag"])
    if finished_with_settings(run_dir, settings):
        print(f"[{STEP}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, settings)
    greedy, _, greedy_runs = read_rows("greedy", exp["model"], exp["greedy_tag"], exp["greedy_shards"], "greedy.jsonl",
                                       key=lambda r: r["text_id"])
    greedy = {r["text_id"]: r for r in greedy}
    judge_run = shard_runs(JUDGE, exp["model"], exp["greedy_judge_tag"], 1)[0]
    js = read_run_card(judge_run)["settings"]
    if (js["source_step"], js["source_tag"], js["source_shards"]) != ("greedy", exp["greedy_tag"], exp["greedy_shards"]):
        raise UpstreamError(f"the judge run {exp['greedy_judge_tag']} judged {js['source_step']}/{js['source_tag']}, not this greedy run")
    verdicts = load_verdicts(judge_run)
    answers, _, answer_runs = read_rows("answer", exp["model"], exp["answer_tag"], exp["answer_shards"], "candidates.jsonl",
                                        key=lambda r: r["text_id"])
    candidates = {r["text_id"]: r["candidates"] for r in answers}
    for tid, cs in candidates.items():
        if [c["candidate"] for c in cs] != list(range(len(cs))):
            raise UpstreamError(f"text {tid}: the answer run's candidates are not numbered 0, 1, ... in order")
    merge_run = shard_runs(MERGE, exp["model"], exp["merge_tag"], 1)[0]
    merge_judge = shard_runs(JUDGE, exp["model"], read_run_card(merge_run)["settings"]["judge_tag"], 1)[0]
    ms = read_run_card(merge_judge)["settings"]
    if (ms["source_step"], ms["source_tag"], ms["source_shards"]) != ("answer", exp["answer_tag"], exp["answer_shards"]):
        raise UpstreamError(f"the merge run {exp['merge_tag']} was built from {ms['source_step']}/{ms['source_tag']}, "
                            f"not from the answer run {exp['answer_tag']}")
    options = load_options(merge_run)
    scopes = {f"greedy/{exp['greedy_tag']}": scope_of(read_run_card(greedy_runs[0])),
              f"answer/{exp['answer_tag']}": scope_of(read_run_card(answer_runs[0])),
              run_ref(judge_run): scope_of(read_run_card(judge_run)), run_ref(merge_judge): scope_of(read_run_card(merge_judge)),
              run_ref(merge_run): scope_of(read_run_card(merge_run))}
    if len(set(scopes.values())) != 1:
        raise UpstreamError(f"the runs cover different scopes of texts, never compared: {scopes}")
    scope = next(iter(scopes.values()))
    questions = scope_questions(load_questions(inputs_dir()), scope)
    text_of = {qid: t["text_id"] for t in texts(questions) for qid in t["qids"]}
    selected = "select_run" in exp
    if selected:
        choices, method_runs = {}, []
        picks = load_selection(exp["select_run"], exp["model"], merge_run, {
            q["qid"]: text_of[q["qid"]] for q in questions if q["source"] == POPQA and text_of[q["qid"]] in greedy})
    else:
        asked = {t for t, r in options.items() if len(r["options"]) >= MIN_ASKED}
        choices, choose_runs = load_choices(exp["model"], exp["choose_tag"], exp["choose_shards"], asked, exp["merge_tag"])
        method_runs = [run_ref(r) for r in choose_runs]
    if not (set(greedy) == set(options) == set(verdicts) == set(candidates)):
        raise UpstreamError("the greedy run, its judge run, the answer run and the merge run do not hold the same texts")
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(exp["file"]),
                   upstream_runs=[*(run_ref(r) for r in (*greedy_runs, judge_run, *answer_runs, merge_run)),
                                  *([exp["select_run"]] if selected else method_runs)], **scope_field(scope))
    rows = []
    for q in questions:
        tid = text_of[q["qid"]]
        if tid not in greedy or (selected and q["qid"] not in picks):
            continue                                         # a smoke run's texts; a select run: PopQA's questions only
        v = verdicts[tid]
        answers = select_answers(picks[q["qid"]], options[tid]["options"]) if selected else None
        row = question_row(q, greedy[tid]["text"], v["answers"][0] if v["labels"][0] == ANSWER else [],
                           v["labels"][0] != UNSURE, options[tid]["options"], choices.get(tid, []), candidates[tid],
                           answers=answers)
        if selected:
            row.update(method_guessed=picks[q["qid"]]["guessed"], method_zero_vote=picks[q["qid"]]["zero_vote"],
                       transition=transition(row["greedy_main_answer"], row["method_main_answer"]))
        rows.append(row)
    write_jsonl(run_dir / QUESTIONS_FILE, rows)
    rewritten = {q["qid"].split(":", 1)[1] for q in questions if q["source"] == DISAMB}
    tables = [(SUMMARY_FILE, list(SUMMARY_COLUMNS), summary(rows, exp["n_boot"], exp["seed"], level, rewritten)),
              (COUNTS_FILE, list(COUNTS_COLUMNS), counts(rows, rewritten)),
              (POSITIONS_FILE, list(POSITIONS_COLUMNS), positions(rows))]
    if selected:
        method = {p["method"] for p in picks.values()}
        if len(method) != 1:
            raise UpstreamError(f"the select run {exp['select_run']} holds picks of methods {sorted(method)}")
        tables.append((TRANSITIONS_FILE, list(TRANSITIONS_COLUMNS), transitions(rows, rewritten, method.pop())))
    for name, cols, table in tables:
        with open(run_dir / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
            w.writeheader()
            w.writerows(table)
    complete_cpu_run(STEP, run_dir, QUESTIONS_FILE, run_readme, len(rows))
    print(json.dumps({"run": run_ref(run_dir), "questions": len(rows)}))
    return run_dir
