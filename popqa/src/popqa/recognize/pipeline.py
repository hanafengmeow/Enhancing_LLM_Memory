"""The recognize step (design 2.4, 5, 6, 8, 9), ``run_recognize``: the model's recognition of every option of each PopQA
text's pool (the merge run the experiment file's pools table names for the model and K), one inference per distinct
question text. Scheme A (binary): one prompt per option, the log p of the Yes and No labels
(shared_core.recognition.binary). Scheme B (comparative): n windows of up to group_size options per pool of n
(grouping.schedule), each answered greedily up to its own budget and parsed exactly (comparative). Raw rows only;
selection is the select step's. Written batch by batch and resumable; shardable by text (--shard K/N).

Refused before the model is touched: an experiment file with a key missing, unknown or out of range; a model or K
outside its pools table; a pool that does not bind (common/pool_binding.py); a text without a merge row; for B, a pool whose texts
a reply could not name exactly (comparative.check_shown: the reserved reply, a duplicate, outer white space)."""

from __future__ import annotations

from pathlib import Path

import yaml

from shared_core.common.answer_runs.batches import append_batches, plan_batches
from shared_core.common.config import ConfigError, check_keys, model_spec
from shared_core.common.files import compress_jsonl, jsonl_line, write_text_atomic
from shared_core.common.runs import (RunConfigError, STARTED, check_settings, default_tag, experiment_entry,
                                     file_entry, finished_with_settings, new_run_dir, read_run_card, run_ref,
                                     write_run_card)
from shared_core.common.shards import SHARD_FIELD, shard_card, shard_tag
from shared_core.llm.batching import token_ids
from shared_core.llm.continuation import prompt_sha256
from shared_core.llm.generation import stop_token_ids
from shared_core.llm.loading import IDENTITY_KEYS
from shared_core.recognition import grouping
from shared_core.recognition.registry import method
from shared_core.recognition.settings import METHOD_KEYS, check_method_settings

from ..common.answer_run import finish_run, inputs_dir, model_for_run
from ..common.decoding import turn_end_ids
from ..common.experiment import experiment_file
from ..common.pool_binding import bind_pool
from ..common.pool_candidates import pool_rows, popqa_texts, to_questions
from ..common.questions import FILES, MANIFEST
from .prompts import binary_prompt, load_template, template_sha256, window_prompt
from .results import POOLS_FILE, ROW_COLUMNS, ROWS_FILE, STEP, run_readme

COMMON = ("description", "step", "method", "tag", "pools", "prompt", "batch_size")


def load_settings(exp_name: str | Path, model: str, k: int) -> dict:
    """The settings of a recognize experiment file for ``model`` and ``k`` (every key required and checked: the
    method's keys by the core's rule, recognition.settings), with ``model``, ``k``, ``pool`` (the pools table's
    reference) and ``file`` (the path read)."""
    file = experiment_file(exp_name)
    e = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    check_method_settings(e, file.name)
    keys = COMMON + METHOD_KEYS[e["method"]]
    check_keys(e, keys, file.name)
    missing = [x for x in keys if x not in e]
    if missing:
        raise ConfigError(f"{file.name}: missing keys {missing} (every key is required)")
    if e["step"] != STEP:
        raise ConfigError(f"{file.name}: step is {e['step']!r}, this is the {STEP!r} step")
    blank = [x for x in ("description", "tag", "prompt") if not isinstance(e[x], str) or not e[x].strip()]
    if blank or isinstance(e["batch_size"], bool) or not isinstance(e["batch_size"], int) or e["batch_size"] < 1:
        raise ConfigError(f"{file.name}: {blank} must be non-empty text, batch_size an integer of at least 1")
    model_spec(model)                                          # a key of models.yaml, else ConfigError
    table = e["pools"] if isinstance(e["pools"], dict) else {}
    if model not in table or not isinstance(table[model], dict) or k not in table[model]:
        raise ConfigError(f"{file.name}: no pool of model {model!r} at K {k} in its pools table")
    try:
        load_template(e["prompt"], e["method"])
    except ValueError as err:
        raise ConfigError(f"{file.name}: prompt: {err}") from None
    return {**e, "model": model, "k": k, "pool": table[model][k], "file": file}


def run_tag(s: dict, limit: int | None) -> str:
    """``<method>-k<K>-<tag>``, with ``-smoke<N>`` for --limit N (a shard adds its suffix)."""
    base = f"{s['method']}-k{s['k']}-{s['tag']}"
    return base if limit is None else f"{base}-{default_tag(limit)}"


def _preflight(s: dict, pools: list[dict]) -> None:
    """B: every pool's texts must be nameable exactly and alone by a reply (a window shows a subset of its pool)."""
    if s["method"] == "comparative":
        for p in pools:
            try:
                method("comparative").check_shown([o["text"] for o in p["options"]], s["reply_format"], s["empty_reply"])
            except ValueError as err:
                raise ValueError(f"text {p['text_id']}: {err}") from None


def _settings(s: dict, n_texts: int, limit, shard) -> dict:
    keep = [x for x in COMMON + METHOD_KEYS[s["method"]] if x not in ("description", "step", "pools")]
    return {**{x: s[x] for x in keep}, "model": s["model"], "k": s["k"], "pool": s["pool"], "n_texts": n_texts,
            "limit": limit, "inputs": sorted(FILES.values()), "prompt_file": s["prompt"],
            "prompt_sha256": template_sha256(s["prompt"]), SHARD_FIELD: shard_card(shard)}


def _binary(s, model, tokenizer, pools, template):
    questions = to_questions(pools)
    items = method("binary").items(questions)
    text_of = {q.question_id: q.fields["question"] for q in questions}

    def answer(b, batch):
        prompts = [binary_prompt(tokenizer, template, text_of[it["question_id"]], it["text"]) for it in batch]
        rows = method("binary").score_rows(model, tokenizer, prompts, batch, s["labels"], s["batch_size"], s["top_k"])
        return [{**r, "batch_index": b} for r in rows]
    return items, (lambda it: (it["question_id"], it["candidate_id"])), answer


def _comparative(s, model, tokenizer, pools, template):
    cmp = method("comparative")
    items = []
    for p in pools:
        n, texts = len(p["options"]), [o["text"] for o in p["options"]]
        for w, members in enumerate(grouping.schedule(n, s["group_size"], s["seed"], p["text_id"], s["k"])):
            shown = [texts[i] for i in members]
            items.append({"question_id": p["text_id"], "question": p["question"], "window": w, "members": list(members),
                          "shown": shown, "budget": cmp.budget(tokenizer, shown, s["reply_format"], s["empty_reply"],
                                                               s["reply_margin_tokens"])})
    stops = stop_token_ids(model, tokenizer) | turn_end_ids(tokenizer)

    def answer(b, batch):
        prompts = [window_prompt(tokenizer, template, it["question"], it["shown"]) for it in batch]
        out = cmp.generate_windows(model, tokenizer, prompts, [it["budget"] for it in batch], s["batch_size"], stops)
        rows = []
        for it, p, g in zip(batch, prompts, out):
            parsed = cmp.parse_reply(g["text"], g["finish_reason"], it["shown"], s["reply_format"], s["empty_reply"])
            rows.append({"question_id": it["question_id"], "window": it["window"], "members": it["members"],
                         "shown": it["shown"], "prompt_sha256": prompt_sha256(token_ids(tokenizer, p)),
                         "budget": g["budget"], "text": g["text"], "token_ids": g["token_ids"],
                         "token_logps": g["token_logps"], "finish_reason": g["finish_reason"], **parsed,
                         "batch_index": b})
        return rows
    return items, (lambda it: (it["question_id"], it["window"])), answer


PLANS = {"binary": _binary, "comparative": _comparative}


def run_recognize(exp_name: str | Path, model_key: str, k: int, limit: int | None = None,
                  shard: tuple[int, int] | None = None, accept_code_change: str | None = None, model=None,
                  tokenizer=None) -> Path:
    """The recognize run of an experiment file for ``model_key`` and ``k`` (or shard K of N of it). ``model`` /
    ``tokenizer``: an already loaded model (the tests' tiny one); else the model is loaded. Returns the run folder."""
    s = load_settings(exp_name, model_key, k)
    pool = bind_pool(s["pool"], model_key, k)
    texts = popqa_texts(limit, shard)
    if not texts:
        raise RunConfigError("no question texts for this run")
    pools = pool_rows(texts, pool["options"])
    _preflight(s, pools)
    settings = _settings(s, len(texts), limit, shard)
    run_dir = new_run_dir(STEP, model_key, shard_tag(run_tag(s, limit), shard))
    rows_file = run_dir / ROWS_FILE[s["method"]]
    if finished_with_settings(run_dir, settings, ignore=IDENTITY_KEYS):
        for f in (rows_file, run_dir / POOLS_FILE):
            if f.exists():
                compress_jsonl(f)
        print(f"[{STEP}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, settings, ignore=IDENTITY_KEYS, accept_code_change=accept_code_change)
    write_run_card(run_dir, status=STARTED, settings={**(read_run_card(run_dir) or {}).get("settings", {}), **settings},
                   **experiment_entry(s["file"]), upstream_runs=pool["upstream"], compressed=True,
                   inputs=[file_entry(inputs_dir() / f) for f in (*sorted(FILES.values()), MANIFEST)])
    write_text_atomic(run_dir / POOLS_FILE, "".join(jsonl_line(p) for p in pools))
    model, tokenizer = model_for_run(run_dir, model_key, settings, model, tokenizer)
    template = load_template(s["prompt"], s["method"])
    items, key_of, answer = PLANS[s["method"]](s, model, tokenizer, pools, template)
    write_run_card(run_dir, expected={STEP: len(items)})
    rows_file.touch()                                          # a shard of empty pools only asks nothing
    append_batches(rows_file, plan_batches(items, s["batch_size"]), key_of, answer, STEP, ROW_COLUMNS[s["method"]],
                   row_key=lambda r: (r["question_id"], r["candidate_id" if s["method"] == "binary" else "window"]))
    finish_run(STEP, run_dir, rows_file.name, run_readme)
    compress_jsonl(run_dir / POOLS_FILE)
    return run_dir
