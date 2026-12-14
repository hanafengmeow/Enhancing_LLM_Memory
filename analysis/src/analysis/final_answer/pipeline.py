"""The final_answer analysis (README.md), CPU only, in two commands with the readers between them:

``run_export``: reads the experiment file (every key required) and the choose runs of the names question it names
    (common/starts_rows.py: streamed, only the written answer kept), and writes the replies in the readers' scope as
    batches to analysis/data/cache/final_answer/<model>_<tag>/ (batches.export_batches). No run folder is written.
``run_labels``: checks the readers' label files against that export (batches.read_labels) and writes the run
    data/runs/final_answer/<date>_<model>_<tag>/ (results.py); the same command on a complete run does nothing.

Refused: an experiment file with a key missing or unknown or a value out of range; choose runs that do not fit
(common/starts_rows.py); a second export into a folder that holds one (the items would be renumbered: a new tag); an
import whose export is of another model, other choose runs, another batch size or another scope rule than the
experiment file and the code name today; label files that do not fit (batches.read_labels); a run folder holding
other settings. All before a run folder is written.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from shared_core.common.config import ConfigError, path
from shared_core.common.files import write_jsonl, write_text_atomic
from shared_core.common.runs import (COMPLETE, STARTED, check_settings, experiment_entry, file_entry, finished_with_settings,
                                     model_slug, new_run_dir, run_ref, write_run_card)

from ..common import starts_rows
from ..common.experiment import load_experiment
from ..common.replies import NONE, PARAGRAPH_RULE, SCOPE_RULE
from .batches import INSTRUCTIONS, MANIFEST, LabelError, export_batches, read_labels, scope_items
from .results import LABEL_COLUMNS, LABELS_FILE, READERS_FILE, STEP, run_readme

KEYS = ("description", "step", "model", "tag", *starts_rows.KEYS, "batch_size")
QUESTION = "people"                                  # the choose runs read are about a people run: the names question
EXPORT_DIR = ("cache", STEP)                         # under analysis/data/: the batches and the readers' label files, by model and tag


def load_final_answer_experiment(name: str | Path) -> dict:
    exp = load_experiment(name, STEP, KEYS, ("batch_size",))
    starts_rows.check_section(exp, exp["file"].name)
    return exp


def export_dir(exp: dict) -> Path:
    return path("data").joinpath(*EXPORT_DIR, f"{model_slug(exp['model'])}_{exp['tag']}")


def settings_of(exp: dict) -> dict:
    """What an export must agree with, from the experiment file and the rules of the code."""
    return {"model": exp["model"], **{k: exp[k] for k in starts_rows.KEYS}, "scope_rule": SCOPE_RULE, "paragraph_rule": PARAGRAPH_RULE}


def run_export(exp_name: str | Path) -> Path:
    """Write the readers' batches of an experiment file; returns the folder."""
    exp = load_final_answer_experiment(exp_name)
    out = export_dir(exp)
    if (out / MANIFEST).exists():
        raise ConfigError(f"{out} already holds an export; a new export needs a new tag")
    rows = starts_rows.load_choose_rows(exp, exp["model"], QUESTION, starts_rows.REPLY_COLUMNS)
    items = scope_items(rows["questions"], rows["read_ids"])
    about = {**settings_of(exp), "choose_runs": rows["runs"], "papers_sha256": rows["papers_sha256"],
             "replies": sum(len(rows["questions"].get(pid, [])) for pid in rows["read_ids"])}
    m = export_batches(items, out, exp["batch_size"], about)
    print(json.dumps({"export": str(out), "replies": about["replies"], "in_scope": len(items), "batches": m["batches"],
                      "instructions": str(INSTRUCTIONS)}))
    return out


def run_labels(exp_name: str | Path, tag: str | None = None, accept_code_change: str | None = None) -> Path:
    """The final_answer run of an experiment file from its export and the readers' label files; returns the run folder."""
    exp = load_final_answer_experiment(exp_name)
    folder = export_dir(exp)
    if not (folder / MANIFEST).exists():
        raise ConfigError(f"{folder} holds no export: run the export first (analysis/scripts/final_answer/export.py)")
    manifest = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    about, want = manifest["about"], settings_of(exp)
    differ = sorted(k for k in want if about.get(k) != want[k])
    if differ or manifest["batch_size"] != exp["batch_size"]:
        raise LabelError(f"{folder} was exported with other settings than the experiment file and the code name now: "
                         f"{differ or ['batch_size']}")
    _, labels, lines = read_labels(folder)
    settings = {**about, "batch_size": manifest["batch_size"], "batches": manifest["batches"], "batches_sha256": manifest["sha256"],
                "instructions": file_entry(INSTRUCTIONS)["file"], "instructions_sha256": manifest["instructions_sha256"]}
    run_dir = new_run_dir(STEP, exp["model"], tag or exp["tag"])
    if finished_with_settings(run_dir, settings):
        print(f"[{STEP}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, settings, accept_code_change=accept_code_change)
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(exp["file"]), upstream_runs=about["choose_runs"],
                   expected={"labels": len(manifest["items"])})
    write_jsonl(run_dir / LABELS_FILE, [{k: r[k] for k in LABEL_COLUMNS} for r in labels])
    write_jsonl(run_dir / READERS_FILE, lines)
    counts = Counter(NONE if r["final"] == NONE else "a paragraph" for r in labels)
    card = write_run_card(run_dir, written={"labels": len(labels)},
                          label_counts={**dict(counts), "cut_before_final": sum(r["cut_before_final"] for r in labels)})
    write_text_atomic(run_dir / "README.md", run_readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    print(json.dumps({"run": run_ref(run_dir), "labels": len(labels), **card["label_counts"]}))
    return run_dir
