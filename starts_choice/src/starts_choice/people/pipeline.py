"""The people step (starts_choice/docs/designdoc.md), ``run_people``: for every paper of the input files, the people
named in the paper's options of one complete lists run, and which of them the names question shows, one person an
option (options.py). CPU only; it reads no true author, scores nothing and chooses nothing. Writes
data/runs/people/<date>_<model>_<tag>/ through shared_core.common.runs; the same command on a complete run does nothing.

Refused: an experiment file with a key missing or unknown or a value out of range; a ``show`` and ``rank_by`` that do
not fit (options.show_problem); no complete lists run of the tag, or two; a lists run of other input files (sha256) or
other papers than the ones read here (common.upstream.check_options_run); a paper whose rows fail the checks
(options.check_rows); a run folder holding other settings. A paper without an option in the lists run has no person:
it is written with none and counted (run.json: options_per_paper, people_per_paper). Not a refusal, a count: the papers
where this step tells another number of people apart than the lists run did (run.json: written.
papers_where_people_differ_from_lists; options.py says why they differ).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import yaml
from shared_core.authorship.people import PEOPLE_RULE
from shared_core.common.config import ConfigError, check_keys, model_spec, path
from shared_core.common.files import compress_jsonl, sha256_file, write_jsonl, write_text_atomic
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, check_settings, experiment_entry, file_entry,
                                     finished_with_settings, new_run_dir, run_ref, write_run_card)

from ..answer.results import load_inputs
from ..common.upstream import check_options_run
from ..lists.results import load_options, run_of_tag
from .options import check_rows, lists_run_people, paper_people, paper_rows, show_problem
from .results import COUNT_RULE, NAME_RULE, OPTIONS_FILE, PEOPLE_FILE, STEP, run_readme

FOLDER = Path(__file__).resolve().parents[3]                 # starts_choice/
EXPERIMENTS_DIR = FOLDER / "config" / "experiments"
KEYS = ("description", "step", "tag", "model", "papers", "lists_tag", "show", "rank_by")


def load_experiment(name: str | Path) -> dict:
    """Every key of KEYS present and none other (no default in code), each checked; returns them with ``file``."""
    p = Path(name)
    file = p.resolve() if p.is_file() else EXPERIMENTS_DIR / p
    if not file.is_file():
        raise ConfigError(f"no experiment file {name} (nor {file})")
    exp = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    check_keys(exp, KEYS, file.name)
    missing = [k for k in KEYS if k not in exp]
    if missing:
        raise ConfigError(f"{file.name}: missing keys {missing} (every key is required)")
    if exp["step"] != STEP:
        raise ConfigError(f"{file.name}: step is {exp['step']!r}, this is the {STEP!r} step")
    files = exp["papers"]
    if not (isinstance(files, list) and files and all(isinstance(f, str) and f.strip() for f in files) and len(set(files)) == len(files)):
        raise ConfigError(f"{file.name}: papers must be a list of different file names of data/inputs/")
    for k in ("description", "tag", "lists_tag"):
        if not isinstance(exp[k], str) or not exp[k].strip():
            raise ConfigError(f"{file.name}: {k} must be non-empty text")
    problem = show_problem(exp["show"], exp["rank_by"])
    if problem:
        raise ConfigError(f"{file.name}: {problem}")
    model_spec(exp["model"])                                   # the lists run's model, a key of models.yaml
    return {**exp, "file": file}


def _per_paper(counts: list[int]) -> dict:
    return {"min": min(counts), "max": max(counts), "mean": round(sum(counts) / len(counts), 3)}


def run_people(exp_name: str | Path, tag: str | None = None) -> Path:
    """The people run of an experiment file; returns its folder."""
    exp = load_experiment(exp_name)
    papers_files = [path("data") / "inputs" / f for f in exp["papers"]]
    ids = [p["paper_id"] for p in load_inputs(papers_files)]         # the ids only: this step reads no true author
    lists_dir = run_of_tag(exp["lists_tag"], exp["model"])
    lists = load_options(lists_dir)
    check_options_run(lists, run_ref(lists_dir), ids, [sha256_file(f) for f in papers_files])
    settings = {"model": exp["model"], "lists_tag": exp["lists_tag"], "lists_run": run_ref(lists_dir), "show": exp["show"],
                "rank_by": exp["rank_by"], "people_rule": PEOPLE_RULE, "name_rule": NAME_RULE, "count_rule": COUNT_RULE,
                "n_papers": len(ids)}
    run_dir = new_run_dir(STEP, exp["model"], tag or exp["tag"])
    if finished_with_settings(run_dir, settings):
        print(f"[{STEP}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, settings)
    done = []                                                        # (paper, option rows, people rows), in the papers' order
    for pid in ids:
        rows, people = paper_rows(paper_people(lists["options"].get(pid, [])), exp["show"], exp["rank_by"])
        try:
            check_rows(pid, rows, people)
        except ValueError as e:
            raise RunConfigError(str(e)) from None
        done.append((pid, rows, people))
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(exp["file"]),
                   inputs=[file_entry(f) for f in papers_files], upstream_runs=[run_ref(lists_dir)])
    options = [{"paper_id": pid, **o} for pid, rows, _ in done for o in rows]
    people = [{"paper_id": pid, **p} for pid, _, rows in done for p in rows]
    compress_jsonl(write_jsonl(run_dir / OPTIONS_FILE, options))
    compress_jsonl(write_jsonl(run_dir / PEOPLE_FILE, people))
    shown, named = [len(rows) for _, rows, _ in done], [len(rows) for _, _, rows in done]
    theirs = [lists_run_people(lists["options"].get(pid, [])) for pid in ids]         # the lists run's own person numbers
    card = write_run_card(
        run_dir,
        written={"papers": len(done), "people": len(people), "options": len(options),
                 "papers_with_options": sum(n > 0 for n in shown), "papers_without_people": sum(n == 0 for n in named),
                 "papers_where_people_differ_from_lists": sum(a != b for a, b in zip(named, theirs))},
        options_per_paper={**_per_paper(shown), "papers_by_number": {str(k): v for k, v in sorted(Counter(shown).items())}},
        people_per_paper=_per_paper(named), lists_run_people=sum(theirs))
    write_text_atomic(run_dir / "README.md", run_readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    print(json.dumps({"run": str(run_dir), **card["written"], "options_per_paper": {k: card["options_per_paper"][k] for k in ("min", "max", "mean")},
                      "people_per_paper": card["people_per_paper"]}))
    return run_dir
