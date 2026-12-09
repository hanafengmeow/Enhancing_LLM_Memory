"""The judge step (docs/designdoc.md), ``run_judge``: every text of a GPU run labelled by the rules (rules.py): each
candidate of an answer run (``source_step: answer``) or the one reply of a greedy run (``source_step: greedy``), read
through common/upstream.py (every shard complete, every text once). CPU only, no model, no cost. The texts the rules
leave unsure are counted in run.json; Claude subagents read them, and the answers the rules may have cut badly, in a
later run of this step (labeller subagent: review.py, scope flagged), and a second subagent run reads the rule answers
a list, a label, a leading phrase or a refusal word marks (scope wide; the audit of 2026-12-09, docs/designdoc.md).

Refused: an experiment file with a key missing or unknown; an upstream run that is partial; a run folder holding
other settings."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from shared_core.common.config import ConfigError, path
from shared_core.common.files import compress_jsonl, sha256_file, write_jsonl
from shared_core.common.runs import (STARTED, check_settings, experiment_entry, finished_with_settings, new_run_dir,
                                     read_run_card, run_ref, write_run_card)

from ..common.answer_run import complete_cpu_run
from ..common.experiment import load_experiment
from ..common.upstream import read_rows, shard_runs
from .results import REVIEW_FILE, STEP, VERDICTS_FILE, load_verdicts, run_readme
from .review import ANSWERS_FILE, FLAGGED, INSTRUCTIONS, MANIFEST, WIDE_SCOPE, ReviewError, export_review, import_review
from .rules import MAX_WORDS, label

KEYS = ("description", "step", "model", "tag", "source_step", "source_tag", "source_shards", "labeller", "rules_tag",
        "review_batch")
SOURCES = {"answer": "candidates.jsonl", "greedy": "greedy.jsonl"}
RULES, SUBAGENT = "rules", "subagent"
LABELLERS = (RULES, SUBAGENT)
REVIEW_DIR = ("cache", "review")                    # under data/: the batches and the subagents' answers, by tag


def load_judge_experiment(name: str | Path) -> dict:
    exp = load_experiment(name, STEP, KEYS, ("source_shards",))
    if exp["source_step"] not in SOURCES:
        raise ConfigError(f"{exp['file'].name}: source_step is one of {sorted(SOURCES)}")
    if exp["labeller"] not in LABELLERS:
        raise ConfigError(f"{exp['file'].name}: labeller is one of {LABELLERS}")
    sub = exp["labeller"] == SUBAGENT
    if sub != (exp["rules_tag"] is not None) or sub != (exp["review_batch"] is not None):
        raise ConfigError(f"{exp['file'].name}: rules_tag and review_batch are set for the subagent labeller only")
    if sub and (isinstance(exp["review_batch"], bool) or not isinstance(exp["review_batch"], int) or exp["review_batch"] < 1):
        raise ConfigError(f"{exp['file'].name}: review_batch must be an integer of at least 1")
    return exp


def review_dir(exp: dict) -> Path:
    return path("data").joinpath(*REVIEW_DIR, exp["tag"])


def _review_inputs(exp: dict):
    """``(run reviewed, its verdicts, the candidates' texts, the questions of the texts, the review scope)`` for the
    subagent labeller. ``rules_tag`` names the judge run reviewed (the key keeps its first name, so the finished runs'
    settings stay as they are): a rules run is reviewed in the scope flagged, a subagent run of the same source once
    more in the scope wide (review.py); anything else is refused."""
    base = shard_runs(STEP, exp["model"], exp["rules_tag"], 1)[0]
    base_card = read_run_card(base)
    bs = base_card["settings"]
    if (bs["source_step"], bs["source_tag"], bs["source_shards"]) != (exp["source_step"], exp["source_tag"], exp["source_shards"]):
        raise ConfigError(f"the judge run {exp['rules_tag']} is not a judge run of {exp['source_step']}/{exp['source_tag']}")
    if bs["labeller"] == SUBAGENT and base_card.get("review_scope", FLAGGED) != FLAGGED:
        raise ConfigError(f"the judge run {exp['rules_tag']} is already a wide review: a third review is not coded")
    scope = FLAGGED if bs["labeller"] == RULES else WIDE_SCOPE
    rows, texts, _ = read_rows(exp["source_step"], exp["model"], exp["source_tag"], exp["source_shards"],
                               SOURCES[exp["source_step"]], key=lambda r: r["text_id"])
    return base, load_verdicts(base), {r["text_id"]: texts_of(exp["source_step"], r) for r in rows}, \
        {t["text_id"]: t["question"] for t in texts}, scope


def run_export(exp_name: str | Path) -> Path:
    """Write the review batches of a subagent experiment file (review.export_review) to data/cache/review/<tag>/;
    refused when that folder already holds batches (a second export would renumber the items). Returns the folder."""
    exp = load_judge_experiment(exp_name)
    if exp["labeller"] != SUBAGENT:
        raise ConfigError(f"{exp['file'].name}: only a subagent experiment file is exported")
    out = review_dir(exp)
    if (out / MANIFEST).exists():
        raise ConfigError(f"{out} already holds an export; a new export needs a new tag")
    base, verdicts, texts, questions, scope = _review_inputs(exp)
    m = export_review(verdicts, texts, questions, out, exp["review_batch"], scope, run_ref(base))
    print(json.dumps({"review_dir": str(out), "scope": scope, "items": len(m["items"]), "batches": m["batches"]}))
    return out


def texts_of(source_step: str, row: dict) -> list[str]:
    """The texts of one upstream row, in order: an answer row's candidates, or a greedy row's reply."""
    return [c["text"] for c in row["candidates"]] if source_step == "answer" else [row["text"]]


def verdict(row: dict, source_step: str) -> dict:
    labelled = [label(t) for t in texts_of(source_step, row)]
    return {"text_id": row["text_id"], "n_candidates": len(labelled), "labels": [l for l, _ in labelled],
            "answers": [[a] if a is not None else [] for _, a in labelled], "how": ["rule"] * len(labelled)}


def run_judge(exp_name: str | Path) -> Path:
    """The judge run of an experiment file: by rules, or (labeller subagent) the rules run with the subagents' review
    imported; the same command on a complete run does nothing. Returns the run folder."""
    exp = load_judge_experiment(exp_name)
    settings = {k: exp[k] for k in KEYS if k not in ("description", "step", "tag")} | {"max_words": MAX_WORDS}
    if exp["labeller"] == SUBAGENT:
        return _run_subagent(exp, settings)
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
    write_jsonl(run_dir / VERDICTS_FILE, out)
    counts = Counter(l for v in out for l in v["labels"])
    complete_cpu_run(STEP, run_dir, VERDICTS_FILE, run_readme, len(out), label_counts=dict(counts))
    print(json.dumps({"run": run_ref(run_dir), "texts": len(out), "labels": dict(counts)}))
    return run_dir


def _run_subagent(exp: dict, settings: dict) -> Path:
    """The judge run of the subagent labeller: the rules run's verdicts with the review imported (review.import_review);
    the batches' and the instructions' sha256 recorded, the subagents' answer lines copied into the run."""
    run_dir = new_run_dir(STEP, exp["model"], exp["tag"])
    if finished_with_settings(run_dir, settings):
        print(f"[{STEP}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, settings)
    base, verdicts, texts, _, scope = _review_inputs(exp)
    folder = review_dir(exp)
    manifest = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    if manifest.get("scope", FLAGGED) != scope:
        raise ReviewError(f"{folder} was exported in the scope {manifest.get('scope', FLAGGED)}, the run reviewed needs {scope}")
    if manifest.get("base_run", run_ref(base)) != run_ref(base):       # the first pass's export predates the field
        raise ReviewError(f"{folder} was exported from {manifest['base_run']}, not from {run_ref(base)}")
    if manifest["batch_size"] != exp["review_batch"]:
        raise ReviewError(f"{folder} was exported in batches of {manifest['batch_size']}, the experiment file says {exp['review_batch']}")
    out, counts = import_review(verdicts, texts, folder)
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(exp["file"]),
                   upstream_runs=[run_ref(base)], review_scope=scope,
                   review={"batches_sha256": manifest["sha256"], "instructions_sha256": sha256_file(INSTRUCTIONS),
                           "base_run_checked": "base_run" in manifest})
    write_jsonl(run_dir / VERDICTS_FILE, list(out.values()))
    write_jsonl(run_dir / REVIEW_FILE, [json.loads(l) for n in range(manifest["batches"])
                                         for l in (folder / ANSWERS_FILE.format(n)).read_text(encoding="utf-8").splitlines() if l.strip()])
    compress_jsonl(run_dir / REVIEW_FILE)
    labels = Counter(l for v in out.values() for l in v["labels"])
    complete_cpu_run(STEP, run_dir, VERDICTS_FILE, run_readme, len(out), label_counts=dict(labels), review_counts=counts)
    print(json.dumps({"run": run_ref(run_dir), "labels": dict(labels), "review": counts}))
    return run_dir
