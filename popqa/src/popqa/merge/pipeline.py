"""The merge step (docs/designdoc.md), ``run_merge``: the options of every text of a complete judge run
(options.options_of), in the judge run's order. CPU only; the gold answers are never read.

Refused: an experiment file with a key missing or unknown; a judge run that is missing, incomplete or twice; a run
folder holding other settings."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from shared_core.common.files import compress_jsonl, write_jsonl, write_text_atomic
from shared_core.common.runs import (COMPLETE, STARTED, check_settings, experiment_entry, finished_with_settings,
                                     new_run_dir, run_ref, write_run_card)

from ..common.experiment import load_experiment
from ..common.upstream import shard_runs
from ..judge.results import STEP as JUDGE, load_verdicts
from .options import options_of
from .results import OPTION_COLUMNS, OPTION_ROW_COLUMNS, OPTIONS_FILE, STEP, run_readme

KEYS = ("description", "step", "model", "tag", "judge_tag")


def run_merge(exp_name: str | Path) -> Path:
    """The merge run of an experiment file; the same command on a complete run does nothing. Returns the run folder."""
    exp = load_experiment(exp_name, STEP, KEYS, ())
    settings = {"model": exp["model"], "judge_tag": exp["judge_tag"]}
    run_dir = new_run_dir(STEP, exp["model"], exp["tag"])
    if finished_with_settings(run_dir, settings):
        print(f"[{STEP}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, settings)
    judge_run = shard_runs(JUDGE, exp["model"], exp["judge_tag"], 1)[0]
    verdicts = load_verdicts(judge_run)
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(exp["file"]),
                   upstream_runs=[run_ref(judge_run)])
    rows = [options_of(v) for v in verdicts.values()]
    for r in rows:
        if set(r) != set(OPTION_ROW_COLUMNS) or any(set(o) != set(OPTION_COLUMNS) for o in r["options"]):
            raise ValueError(f"a merge row of text {r['text_id']} with other fields")
    write_jsonl(run_dir / OPTIONS_FILE, rows)
    sizes = Counter(min(len(r["options"]), 10) for r in rows)
    card = write_run_card(run_dir, written={STEP: len(rows)},
                          options_per_text={("10+" if k == 10 else str(k)): v for k, v in sorted(sizes.items())},
                          unsure_candidates=sum(r["n_unsure"] for r in rows))
    write_text_atomic(run_dir / "README.md", run_readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    compress_jsonl(run_dir / OPTIONS_FILE)
    print(json.dumps({"run": run_ref(run_dir), "texts": len(rows), "options_per_text": card["options_per_text"]}))
    return run_dir
