"""The evaluate step (starts_choice/docs/designdoc.md), ``run_evaluate``: the complete choose runs of every paper read
into the option the model chose in each order (reading.py), scored against the true authors and compared with the
stored greedy answer (endpoints.py: a paper's score is the mean over its orders), and summarised per part, group,
citation band and citation bin (tables.py). CPU only; the one step that reads the true authors.
Writes data/runs/evaluate/<date>_<model>_<tag>/ through shared_core.common.runs; the same command on a complete run
does nothing.

Refused: an experiment file with a key missing or unknown or a value out of range; choose runs that do not fit
(choose.results.load_shards); no complete lists run of the tag, or two; choose runs of other input files (sha256) or
about another lists run than the ones read here; a question that shows another set of options than the paper's; a
paper with enough options to be asked and no question; a run folder holding other settings. All of these before
anything is written.
"""

from __future__ import annotations

import json
from multiprocessing import Pool
from pathlib import Path

import yaml
from shared_core.common.config import ConfigError, check_keys, model_spec, path
from shared_core.common.files import sha256_file, write_text_atomic
from shared_core.common.runs import (COMPLETE, STARTED, UpstreamError, check_settings, experiment_entry, file_entry,
                                     finished_with_settings, new_run_dir, run_ref, write_run_card)

from ..answer.results import load_inputs
from ..choose.results import MIN_ASKED, load_shards
from ..lists.results import load_options, run_of_tag
from .endpoints import paper_row
from .results import BINS_FILE, PAPERS_FILE, STEP, SUMMARY_FILE, run_readme, write_table
from .tables import Bootstrap, bin_table, summary_table

FOLDER = Path(__file__).resolve().parents[3]                 # starts_choice/
EXPERIMENTS_DIR = FOLDER / "config" / "experiments"
COUNTS = ("shards", "bootstrap_n", "workers")
OPERATIONAL = ("workers",)                                   # how it is computed: changes no row
KEYS = ("description", "step", "tag", "model", "papers", "lists_tag", "choose_tag", "shards", "bootstrap_n",
        "bootstrap_seed", "bootstrap_level", *OPERATIONAL)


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
    for k in COUNTS:
        if not isinstance(exp[k], int) or isinstance(exp[k], bool) or exp[k] < 1:
            raise ConfigError(f"{file.name}: {k} must be a whole number, at least 1")
    if not isinstance(exp["bootstrap_seed"], int) or isinstance(exp["bootstrap_seed"], bool):
        raise ConfigError(f"{file.name}: bootstrap_seed must be a whole number")
    level = exp["bootstrap_level"]
    if isinstance(level, bool) or not isinstance(level, (int, float)) or not 0 < level < 1:
        raise ConfigError(f"{file.name}: bootstrap_level must be a number between 0 and 1")
    files = exp["papers"]
    if not (isinstance(files, list) and files and all(isinstance(f, str) and f.strip() for f in files) and len(set(files)) == len(files)):
        raise ConfigError(f"{file.name}: papers must be a list of different file names of data/inputs/")
    for k in ("description", "tag", "lists_tag", "choose_tag"):
        if not isinstance(exp[k], str) or not exp[k].strip():
            raise ConfigError(f"{file.name}: {k} must be non-empty text")
    model_spec(exp["model"])                                   # the runs' model, a key of models.yaml
    return {**exp, "file": file}


def check_questions(lists_ref: str, choose: dict, options: dict[str, list[dict]], papers_sha256: list[str], ids: list[str]) -> None:
    """Refuse (UpstreamError) choose runs that are not about the input files and the lists run read here: other input
    files (data.md: the same sha256 or refuse), another lists run in their settings, a question that does not show
    exactly the paper's options, or a paper of ``ids`` with enough options to be asked (choose's MIN_ASKED) and no
    question. Called before anything is written."""
    if choose["settings"].get("papers_sha256") != papers_sha256:
        theirs = choose["settings"].get("papers_sha256") or []
        raise UpstreamError(f"the choose runs read input files with the sha256 {[s[:8] for s in theirs]}, the input files read "
                            f"here have {[s[:8] for s in papers_sha256]}")
    if choose["settings"].get("options_run") != lists_ref:          # today's names (choose.results.recorded)
        raise UpstreamError(f"the choose runs asked about {choose['settings'].get('options_run')}, the lists run read here is {lists_ref}")
    for pid, rows in choose["questions"].items():
        numbers = sorted(o["option"] for o in options.get(pid, []))
        for q in rows:
            if sorted(q["shown"]) != numbers:
                raise UpstreamError(f"paper {pid}, order {q['order']}: the question shows the options {sorted(q['shown'])[:5]}..., "
                                    f"the lists run has {len(numbers)} options for it")
    unasked = [pid for pid in ids if len(options.get(pid, [])) >= MIN_ASKED and not choose["questions"].get(pid)]
    if unasked:
        raise UpstreamError(f"{len(unasked)} paper(s) have {MIN_ASKED} options or more and no question in the choose runs (the "
                            f"first: {unasked[0]}, {len(options[unasked[0]])} options)")


def _one(job: tuple) -> dict:
    """One paper's row (a worker of the pool; module-level to be picklable)."""
    return paper_row(*job)


def run_evaluate(exp_name: str | Path, tag: str | None = None) -> Path:
    """The evaluate run of an experiment file; returns its folder."""
    exp = load_experiment(exp_name)
    papers_files = [path("data") / "inputs" / f for f in exp["papers"]]
    papers = load_inputs(papers_files)                               # with the gold part: this step scores
    ids = [p["paper_id"] for p in papers]
    lists_dir = run_of_tag(exp["lists_tag"], exp["model"])
    options = load_options(lists_dir)["options"]
    choose = load_shards(exp["choose_tag"], exp["shards"], exp["model"], ids)
    check_questions(run_ref(lists_dir), choose, options, [sha256_file(f) for f in papers_files], ids)
    boot = Bootstrap(exp["bootstrap_n"], exp["bootstrap_seed"], exp["bootstrap_level"])
    settings = {"model": exp["model"], "choose_tag": exp["choose_tag"], "shards": exp["shards"], "choose_runs": choose["runs"],
                "lists_run": run_ref(lists_dir), "n_papers": len(papers),
                "bootstrap": {"n": boot.n, "seed": boot.seed, "level": boot.level, "unit": "author block"},
                **{k: exp[k] for k in OPERATIONAL}}
    run_dir = new_run_dir(STEP, exp["model"], tag or exp["tag"])
    if finished_with_settings(run_dir, settings, ignore=OPERATIONAL):
        print(f"[{STEP}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, settings, ignore=OPERATIONAL)
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(exp["file"]),
                   inputs=[file_entry(f) for f in papers_files], upstream_runs=[*choose["runs"], run_ref(lists_dir)])
    jobs = [(p, options.get(p["paper_id"], []), choose["questions"].get(p["paper_id"], [])) for p in papers]
    if exp["workers"] == 1:
        rows = [_one(j) for j in jobs]
    else:
        with Pool(exp["workers"]) as pool:
            rows = pool.map(_one, jobs, chunksize=20)                 # in the papers' order
    write_table(run_dir, PAPERS_FILE, rows)
    summary = summary_table(rows, boot)
    write_table(run_dir, SUMMARY_FILE, summary)
    write_table(run_dir, BINS_FILE, bin_table(rows, boot))
    overall = next(r for r in summary if (r["part"], r["group"], r["band"]) == ("all", "all", "all"))
    card = write_run_card(
        run_dir,
        written={"papers": len(rows), "papers_asked": sum(r["orders"] > 0 for r in rows),
                 "questions": sum(len(v) for v in choose["questions"].values())},
        all_papers={k: overall[k] for k in ("papers", "greedy_m", "method_m", "d_m", "d_m_low", "d_m_high", "once_recall",
                                             "method_recall", "d_once_recall", "d_once_recall_low", "d_once_recall_high",
                                             "greedy_any", "method_any")})
    write_text_atomic(run_dir / "README.md", run_readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    print(json.dumps({"run": str(run_dir), **card["written"]}))
    return run_dir
