"""The judge step (docs/designdoc.md), ``run_judge``: every text of a GPU run labelled by the rules (rules.py): each
candidate of an answer run (``source_step: answer``) or the one reply of a greedy run (``source_step: greedy``), read
through common/upstream.py (every shard complete, every text once). CPU only, no model, no cost. The texts the rules
leave unsure are counted in run.json; a model resolves them in a later run of this step (not coded yet: OpenRouter or
Claude subagents, chosen by the user when the full run's unsure share is known).

Refused: an experiment file with a key missing or unknown; an upstream run that is partial; a run folder holding
other settings."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from shared_core.common.config import ConfigError, check_keys
from shared_core.common.files import compress_jsonl, write_jsonl, write_text_atomic
from shared_core.common.runs import (COMPLETE, STARTED, check_settings, experiment_entry, finished_with_settings,
                                     new_run_dir, run_ref, write_run_card)

from ..common.experiment import load_experiment
from ..common.upstream import read_rows
from .results import STEP, VERDICT_COLUMNS, VERDICTS_FILE, run_readme
from .rules import MAX_WORDS, label

KEYS = ("description", "step", "model", "tag", "source_step", "source_tag", "source_shards", "labeller")
SOURCES = {"answer": "candidates.jsonl", "greedy": "greedy.jsonl"}
LABELLERS = ("rules",)


def load_judge_experiment(name: str | Path) -> dict:
    exp = load_experiment(name, STEP, KEYS, ("source_shards",))
    if exp["source_step"] not in SOURCES:
        raise ConfigError(f"{exp['file'].name}: source_step is one of {sorted(SOURCES)}")
    if exp["labeller"] not in LABELLERS:
        raise ConfigError(f"{exp['file'].name}: labeller is one of {LABELLERS} (a model labeller is not coded yet)")
    return exp


def texts_of(source_step: str, row: dict) -> list[str]:
    """The texts of one upstream row, in order: an answer row's candidates, or a greedy row's reply."""
    return [c["text"] for c in row["candidates"]] if source_step == "answer" else [row["text"]]


def verdict(row: dict, source_step: str) -> dict:
    labelled = [label(t) for t in texts_of(source_step, row)]
    return {"text_id": row["text_id"], "n_candidates": len(labelled), "labels": [l for l, _ in labelled],
            "answers": [a for _, a in labelled], "how": ["rule"] * len(labelled)}


def run_judge(exp_name: str | Path) -> Path:
    """The judge run of an experiment file; the same command on a complete run does nothing. Returns the run folder."""
    exp = load_judge_experiment(exp_name)
    settings = {k: exp[k] for k in KEYS if k not in ("description", "step", "tag")} | {"max_words": MAX_WORDS}
    run_dir = new_run_dir(STEP, exp["model"], exp["tag"])
    if finished_with_settings(run_dir, settings):
        print(f"[{STEP}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, settings)
    rows, texts, runs = read_rows(exp["source_step"], exp["model"], exp["source_tag"], exp["source_shards"],
                                  SOURCES[exp["source_step"]], key=lambda r: r["text_id"])
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(exp["file"]),
                   upstream_runs=[run_ref(r) for r in runs])
    order = {t["text_id"]: i for i, t in enumerate(texts)}
    out = sorted((verdict(r, exp["source_step"]) for r in rows), key=lambda v: order[v["text_id"]])
    for v in out:
        if set(v) != set(VERDICT_COLUMNS):
            raise ValueError(f"a verdict row with fields {sorted(v)}")
    write_jsonl(run_dir / VERDICTS_FILE, out)
    counts = Counter(l for v in out for l in v["labels"])
    card = write_run_card(run_dir, written={STEP: len(out)}, label_counts=dict(counts))
    write_text_atomic(run_dir / "README.md", run_readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    compress_jsonl(run_dir / VERDICTS_FILE)
    print(json.dumps({"run": run_ref(run_dir), "texts": len(out), "labels": dict(counts)}))
    return run_dir
