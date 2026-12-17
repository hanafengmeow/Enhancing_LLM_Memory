"""The select step (design 7.2), ``run_select``: CPU only. The scores of a recognize run (every shard, read through
recognize.results.load_scores) turned into one pick per PopQA text (policy.pick, top1) and restored to every PopQA qid
of the text, in PopQA's file order. The gold answers are never read; evaluate scores the picks.

``frequency`` instead of a recognize run: the same-pool frequency control of design 7.5, from the merge run of that
reference bound as the recognize step binds it (common/pool_binding.py: complete, its chain of the same input files; the
model and K read from the chain): an option's score is the number of distinct generations that wrote it over K, then
the same top1 and tie digest, over every PopQA text.

Refused: an experiment file with a key missing, unknown or out of range (policy: top1 only, PopQA takes one answer per
question); a recognize run that load_scores refuses; rows that do not cover a pool."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from shared_core.common.config import ConfigError, check_keys
from shared_core.common.files import write_jsonl
from shared_core.common.runs import (STARTED, check_settings, experiment_entry, finished_with_settings, new_run_dir,
                                     resolve_run, run_ref, write_run_card)

from ..common.answer_run import complete_cpu_run, inputs_dir
from ..common.experiment import experiment_file
from ..common.pool_binding import bind_pool
from ..common.pool_candidates import pool_rows, popqa_texts
from ..common.questions import POPQA, load_questions, method_view
from ..recognize.results import load_scores
from .policy import FREQUENCY, frequency_rows, pick
from .results import PREDICTION_COLUMNS, PREDICTIONS_FILE, STEP, run_readme

KEYS = ("description", "step", "tag", "policy", "seed")
POLICIES = ("top1",)


def load_settings(exp_name: str | Path) -> dict:
    file = experiment_file(exp_name)
    e = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    check_keys(e, KEYS, file.name)
    missing = [k for k in KEYS if k not in e]
    if missing:
        raise ConfigError(f"{file.name}: missing keys {missing} (every key is required)")
    if e["step"] != STEP or e["policy"] not in POLICIES:
        raise ConfigError(f"{file.name}: step {e['step']!r} (this is {STEP!r}), policy {e['policy']!r} (one of {POLICIES})")
    if any(not isinstance(e[k], str) or not e[k].strip() for k in ("description", "tag")):
        raise ConfigError(f"{file.name}: description and tag must be non-empty text")
    if isinstance(e["seed"], bool) or not isinstance(e["seed"], int):
        raise ConfigError(f"{file.name}: seed must be an integer")
    return {**e, "file": file}


def _from_scores(scores_ref: str, n_shards: int) -> tuple[dict, list[tuple[dict, list[dict]]], str]:
    """The settings, the (pool, rows) of every text and the run tag's head, from a recognize run."""
    scores = load_scores(scores_ref, n_shards)
    rs = scores["settings"]
    settings = {"scores": scores_ref, "shards": n_shards, "frequency": None, "model": rs["model"],
                "method": rs["method"], "k": rs["k"], "pool": rs["pool"], "limit": rs["limit"],
                "group_size": rs.get("group_size"), "upstream": [scores_ref]}
    texts = [(p, scores["rows"].get(p["text_id"], [])) for p in scores["pools"]]
    return settings, texts, resolve_run(scores_ref).name.split("_", 2)[2]


def _from_frequency(ref: str) -> tuple[dict, list[tuple[dict, list[dict]]], str]:
    """The same from a merge run's option frequencies (module docstring)."""
    pool = bind_pool(ref, None, None)
    settings = {"scores": None, "shards": None, "frequency": ref, "model": pool["model"], "method": FREQUENCY,
                "k": pool["k"], "pool": ref, "limit": None, "group_size": None, "upstream": pool["upstream"]}
    texts = [(p, frequency_rows(pool["options"][p["text_id"]], pool["k"]))
             for p in pool_rows(popqa_texts(None), pool["options"])]
    return settings, texts, f"{FREQUENCY}-k{pool['k']}"


def run_select(exp_name: str | Path, scores_ref: str | None = None, n_shards: int | None = None,
               frequency: str | None = None) -> Path:
    """The select run of an experiment file over the recognize run ``scores_ref`` (its reference without a shard
    suffix) and its ``n_shards`` shards, or over the merge run ``frequency`` (the frequency control); exactly one of
    the two. The same command on a complete run does nothing. Returns the run folder."""
    if (scores_ref is None) == (frequency is None) or (scores_ref is not None and n_shards is None):
        raise ValueError("a select run reads either a recognize run (scores_ref and n_shards) or a merge run (frequency)")
    s = load_settings(exp_name)
    found, texts, head = _from_scores(scores_ref, n_shards) if frequency is None else _from_frequency(frequency)
    upstream, group_size = found.pop("upstream"), found.pop("group_size")
    settings = {**found, "policy": s["policy"], "seed": s["seed"], "tag": s["tag"]}
    run_dir = new_run_dir(STEP, settings["model"], f"{head}-{s['policy']}-{s['tag']}")
    if finished_with_settings(run_dir, settings):
        print(f"[{STEP}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, settings)
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(s["file"]), upstream_runs=upstream)
    by_qid = {}
    for p, rows in texts:
        got = pick(settings["method"], p, rows, s["seed"], group_size)
        for qid in p["qids"]:
            by_qid[qid] = {"qid": qid, "text_id": p["text_id"], "method": settings["method"], "k": settings["k"], **got}
    order = [q["qid"] for q in map(method_view, load_questions(inputs_dir())) if q["source"] == POPQA and q["qid"] in by_qid]
    rows = [by_qid[q] for q in order]
    assert len(rows) == len(by_qid) and all(set(r) == set(PREDICTION_COLUMNS) for r in rows)
    write_jsonl(run_dir / PREDICTIONS_FILE, rows)
    complete_cpu_run(STEP, run_dir, PREDICTIONS_FILE, run_readme, len(rows))
    print(json.dumps({"run": run_ref(run_dir), "questions": len(rows)}))
    return run_dir
