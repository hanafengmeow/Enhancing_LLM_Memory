"""The choose step (docs/designdoc.md), ``run_choose``: for every text of a complete merge run with 2 or more options
(or one shard of them: texts K, K+N, ...), the choice question (question.py) in each of its orders, answered greedily
(decoding.continue_rows: plain greedy whatever the model's generation_config holds) and forward-scored
(common/forward.py); written batch by batch and resumable. A text with 1 option or none is not asked (its option, or
none, is the method's answer: read in evaluate). The written text is stored as written: nothing is matched, parsed or
scored here.

Refused: an experiment file with a key missing or unknown; a merge run missing or incomplete; a run folder holding
other settings, model or chat template; rows that do not fit the run's plan."""

from __future__ import annotations

from pathlib import Path

from shared_core.common.answer_runs.batches import append_batches, plan_batches
from shared_core.common.runs import (STARTED, check_settings, experiment_entry, finished_with_settings,
                                     new_run_dir, read_run_card, run_ref, write_run_card)
from shared_core.common.files import compress_jsonl
from shared_core.common.shards import SHARD_FIELD, shard_card, shard_tag, take_shard
from shared_core.llm.batching import token_ids
from shared_core.llm.loading import IDENTITY_KEYS

from ..common.answer_run import finish_run, model_for_run, run_texts, scope_of
from ..common.decoding import GREEDY, continue_rows
from ..common.experiment import load_experiment
from ..common.forward import forward_scores
from ..common.upstream import shard_runs
from ..merge.results import STEP as MERGE, load_options
from .question import orders, prompt_sha256, question_prompt
from .results import CHOICE_COLUMNS, CHOICES_FILE, STEP, run_readme

KEYS = ("description", "step", "model", "tag", "merge_tag", "n_orders", "seed", "margin_tokens", "batch_size")
POSITIVE_INTS = ("n_orders", "margin_tokens", "batch_size")
MIN_ASKED = 2                     # a text with fewer options is not asked


def plan_items(options: dict[str, dict], questions: dict[str, str], tokenizer, exp: dict, shard) -> list[dict]:
    """Every question to ask, text by text (the merge run's order, then shard K of N's share of the texts), each order
    of a text one item ``{"text_id", "question", "order", "shift", "shown", "texts", "cap"}``."""
    asked = take_shard([r for r in options.values() if len(r["options"]) >= MIN_ASKED], shard)
    items = []
    for r in asked:
        cap = max(len(token_ids(tokenizer, o["text"])) for o in r["options"]) + exp["margin_tokens"]
        for o in orders(r["options"], exp["seed"], r["text_id"], exp["n_orders"]):
            items.append({"text_id": r["text_id"], "question": questions[r["text_id"]], "cap": cap, **o})
    return items


def run_choose(exp_name: str | Path, tag: str | None = None, accept_code_change: str | None = None, model=None,
               tokenizer=None, shard: tuple[int, int] | None = None) -> Path:
    """The choose run of an experiment file (or shard K of N of it). ``model``/``tokenizer``: an already loaded model
    (the tests' tiny one); else the experiment's model is loaded. Returns the run folder."""
    exp = load_experiment(exp_name, STEP, KEYS, POSITIVE_INTS)
    merge_run = shard_runs(MERGE, exp["model"], exp["merge_tag"], 1)[0]
    options = load_options(merge_run)
    settings = {**{k: exp[k] for k in KEYS if k not in ("description", "step", "tag")}, "prompt_file": "choose_answer.txt",
                "prompt_sha256": prompt_sha256(), "decoding": GREEDY, SHARD_FIELD: shard_card(shard)}
    run_dir = new_run_dir(STEP, exp["model"], shard_tag(tag or exp["tag"], shard))
    if finished_with_settings(run_dir, settings, ignore=IDENTITY_KEYS):
        if (run_dir / CHOICES_FILE).exists():
            compress_jsonl(run_dir / CHOICES_FILE)
        print(f"[{STEP}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, settings, ignore=IDENTITY_KEYS, accept_code_change=accept_code_change)
    write_run_card(run_dir, status=STARTED, settings={**(read_run_card(run_dir) or {}).get("settings", {}), **settings},
                   **experiment_entry(exp["file"]), upstream_runs=[run_ref(merge_run)], compressed=True)
    model, tokenizer = model_for_run(run_dir, exp["model"], settings, model, tokenizer)
    questions = {t["text_id"]: t["question"] for t in run_texts(None, None, scope_of(read_run_card(merge_run)))}
    items = plan_items(options, questions, tokenizer, exp, shard)
    write_run_card(run_dir, expected={STEP: len(items)})
    (run_dir / CHOICES_FILE).touch()                  # a shard whose texts all have fewer than 2 options asks nothing

    def answer(b: int, batch: list[dict]) -> list[dict]:
        rows = [token_ids(tokenizer, question_prompt(tokenizer, it["question"], it["texts"])) for it in batch]
        written = continue_rows(model, tokenizer, rows, max(it["cap"] for it in batch), exp["batch_size"])
        scores = forward_scores(model, tokenizer, [(f"{it['text_id']}|{it['order']}", r, g.token_ids)
                                                   for it, r, g in zip(batch, rows, written)], exp["batch_size"])
        return [{"text_id": it["text_id"], "order": it["order"], "shift": it["shift"], "shown": it["shown"],
                 "n_options": len(it["shown"]), "batch_index": b, "max_new_tokens": it["cap"], "text": g.text,
                 "token_ids": g.token_ids, "finish_reason": g.finish_reason, "stop_token_id": g.stop_token_id,
                 "n_tokens": g.n_tokens, **s} for it, g, s in zip(batch, written, scores)]

    append_batches(run_dir / CHOICES_FILE, plan_batches(items, exp["batch_size"]), lambda it: (it["text_id"], it["order"]),
                   answer, STEP, CHOICE_COLUMNS, row_key=lambda r: (r["text_id"], r["order"]))
    return finish_run(STEP, run_dir, CHOICES_FILE, run_readme)
