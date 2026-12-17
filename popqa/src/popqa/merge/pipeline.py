"""The merge step (docs/designdoc.md), ``run_merge``: the options of every text of a complete judge run
(options.options_of), in the judge run's order, from the first ``first_candidates`` candidates of each text (``all``,
or the first N: the starts with the N most likely first tokens; the user, 2026-12-14: groups of the first 8 and the
first 16 beside all, as starts_choice has them). CPU only; the gold answers are never read.

Refused: an experiment file with a key missing or unknown; a ``first_candidates`` neither ``all`` nor an integer of at
least 1, or above a text's candidates; a judge run that is missing, incomplete or twice; a run folder holding other
settings."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from shared_core.common.config import ConfigError
from shared_core.common.files import write_jsonl
from shared_core.common.runs import (STARTED, check_settings, experiment_entry, finished_with_settings, new_run_dir,
                                     read_run_card, run_ref, write_run_card)

from ..common.answer_run import complete_cpu_run, scope_field, scope_of
from ..common.experiment import load_experiment, override_fields, with_model
from ..common.upstream import shard_runs
from ..judge.results import STEP as JUDGE, load_verdicts
from .options import options_of
from .results import OPTIONS_FILE, STEP, run_readme

KEYS = ("description", "step", "model", "tag", "judge_tag", "first_candidates")
ALL = "all"                                                  # first_candidates: every candidate of the text


def first_of(value) -> int | None:
    """``first_candidates`` as options_of takes it: None for ``all``, else an integer of at least 1 (refused otherwise)."""
    if value == ALL:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigError(f"first_candidates must be {ALL!r} or an integer of at least 1, not {value!r}")
    return value


def run_merge(exp_name: str | Path, model_key: str | None = None) -> Path:
    """The merge run of an experiment file (``model_key``: --model, that model's judge run of the same tag,
    experiment.with_model); the same command on a complete run does nothing. Returns the run folder."""
    exp = with_model(load_experiment(exp_name, STEP, KEYS, ()), model_key)
    first = first_of(exp["first_candidates"])
    settings = {"model": exp["model"], "judge_tag": exp["judge_tag"]}
    if first is not None:           # merge/2026-12-09_qwen3-32b_starts-all2 (every candidate) was written before the key
        settings["first_candidates"] = first
    run_dir = new_run_dir(STEP, exp["model"], exp["tag"])
    if finished_with_settings(run_dir, settings):
        print(f"[{STEP}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, settings)
    judge_run = shard_runs(JUDGE, exp["model"], exp["judge_tag"], 1)[0]
    verdicts = load_verdicts(judge_run)
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(exp["file"]),
                   upstream_runs=[run_ref(judge_run)], **override_fields(exp), **scope_field(scope_of(read_run_card(judge_run))))
    rows = [options_of(v, first) for v in verdicts.values()]
    write_jsonl(run_dir / OPTIONS_FILE, rows)
    sizes = Counter(min(len(r["options"]), 10) for r in rows)
    card = complete_cpu_run(STEP, run_dir, OPTIONS_FILE, run_readme, len(rows),
                            options_per_text={("10+" if k == 10 else str(k)): v for k, v in sorted(sizes.items())},
                            unsure_candidates=sum(r["n_unsure"] for r in rows))
    print(json.dumps({"run": run_ref(run_dir), "texts": len(rows), "options_per_text": card["options_per_text"]}))
    return run_dir
