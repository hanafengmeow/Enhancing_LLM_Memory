"""The lists step (starts_choice/docs/designdoc.md), ``run_lists``: for every paper of the complete answer runs, the
candidates the judge run labelled with a kept label, among the first ``first_candidates`` of the paper's pool (``all``,
or the first N: the starts with the N most likely first tokens; the user, 2026-12-01: "再做一轮 8 个 head 的"), are
grouped into distinct author lists, the options of the choice
question (options.py). CPU only; it reads no true author, scores nothing and chooses nothing. Writes
data/runs/lists/<date>_<model>_<tag>/ through shared_core.common.runs; the same command on a complete run does nothing.

Refused: an experiment file with a key missing or unknown or a value out of range; answer runs that do not fit
(answer.results.load_shards); no complete judge run of the tag, or two; a judge run of other answer runs, of another
pool, of a part of the papers, or without a verdict for a paper; a verdict with another number of labels than the
paper has candidates; a paper whose options fail the checks (options.check_options); a ``first_candidates`` above a paper's
candidates; a run folder holding other settings. A paper may end with no option (every list flagged, or no kept candidate): it is written with none and
counted (run.json: options_per_paper).
"""

from __future__ import annotations

import json
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import yaml
from shared_core.authorship.lists import LIST_RULE
from shared_core.common.config import ConfigError, check_keys, model_spec, path
from shared_core.common.files import compress_jsonl, write_jsonl, write_text_atomic
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, UpstreamError, check_settings, experiment_entry,
                                     file_entry, finished_with_settings, new_run_dir, run_ref, write_run_card)

from ..answer.results import load_inputs, load_shards
from ..judge.results import LABELS, load_verdicts, run_of_tag
from .options import KEEPABLE, check_options, paper_options
from .results import CANDIDATES_FILE, CUT_RULE, FLAG_MEANING, FLAGGED_FILE, OPTIONS_FILE, REPEAT_RULE, STEP, run_readme

FOLDER = Path(__file__).resolve().parents[3]                 # starts_choice/
EXPERIMENTS_DIR = FOLDER / "config" / "experiments"
COUNTS = ("shards", "workers")
OPERATIONAL = ("workers",)                                   # how it is computed: changes no row
KEYS = ("description", "step", "tag", "model", "answer_tag", "shards", "papers", "judge_tag", "first_candidates", "keep",
        "exclude_flags", *OPERATIONAL)
ALL = "all"                                                  # first_candidates: every candidate of the pool


def recorded(settings: dict) -> dict:
    """A run card's settings with today's names: a run written before ``first_candidates`` existed read every candidate
    (lists/2026-12-01_qwen3-32b_starts-all-v3)."""
    return {"first_candidates": ALL, **settings}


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
    files, keep = exp["papers"], exp["keep"]
    if not (isinstance(files, list) and files and all(isinstance(f, str) and f.strip() for f in files) and len(set(files)) == len(files)):
        raise ConfigError(f"{file.name}: papers must be a list of different file names of data/inputs/")
    if not (isinstance(keep, list) and keep and len(set(keep)) == len(keep) and all(k in KEEPABLE for k in keep)):
        raise ConfigError(f"{file.name}: keep must be a list of different labels of {KEEPABLE} (a candidate of another label "
                          "holds no names to enter with)")
    flags = exp["exclude_flags"]
    if not (isinstance(flags, list) and len(set(flags)) == len(flags) and all(f in FLAG_MEANING for f in flags)):
        raise ConfigError(f"{file.name}: exclude_flags must be a list (it may be empty) of different flags of {tuple(FLAG_MEANING)}")
    first = exp["first_candidates"]
    if first != ALL and (not isinstance(first, int) or isinstance(first, bool) or first < 1):
        raise ConfigError(f"{file.name}: first_candidates is {ALL!r} or a whole number, at least 1")
    for k in ("description", "tag", "answer_tag", "judge_tag"):
        if not isinstance(exp[k], str) or not exp[k].strip():
            raise ConfigError(f"{file.name}: {k} must be non-empty text")
    model_spec(exp["model"])                                   # the answer runs' model, a key of models.yaml
    return {**exp, "file": file}


def check_judge(judge: dict, judge_ref: str, shards: dict, ids: list[str]) -> None:
    """Refuse (UpstreamError) a judge run that is not of these answer runs and of all these papers (module docstring)."""
    s = judge["card"]["settings"]
    for key, want in (("answer_runs", shards["runs"]), ("pool", shards["settings"]["pool"]), ("limit", None)):
        if s.get(key) != want:
            raise UpstreamError(f"{judge_ref}: its {key} is {s.get(key)!r}, the answer runs read here give {want!r}")
    missing = [pid for pid in ids if pid not in judge["verdicts"]]
    if missing or len(judge["verdicts"]) != len(ids):
        raise UpstreamError(f"{judge_ref}: {len(judge['verdicts'])} verdicts for {len(ids)} papers; {len(missing)} papers have "
                            f"none (the first: {missing[0] if missing else None})")
    for pid in ids:
        if len(judge["verdicts"][pid]["labels"]) != len(shards["candidates"][pid]):
            raise UpstreamError(f"{judge_ref}: paper {pid} has {len(judge['verdicts'][pid]['labels'])} labels for "
                                f"{len(shards['candidates'][pid])} candidates")


def _one(job: tuple) -> tuple:
    """One paper: ``(paper, candidate rows, option rows, flagged list rows)``, checked (a worker of the pool; module-level
    to be picklable)."""
    pid, candidates, labels, names, keep, exclude = job
    try:
        rows, options, flagged = paper_options(candidates, labels, names, keep, exclude)
        check_options(pid, options, flagged, exclude)
    except ValueError as e:
        raise RunConfigError(str(e)) from None
    return pid, rows, options, flagged


def run_lists(exp_name: str | Path, tag: str | None = None) -> Path:
    """The lists run of an experiment file; returns its folder."""
    exp = load_experiment(exp_name)
    papers_files = [path("data") / "inputs" / f for f in exp["papers"]]
    ids = [p["paper_id"] for p in load_inputs(papers_files)]         # the ids only: this step reads no true author
    shards = load_shards(exp["answer_tag"], exp["shards"], exp["model"], ids)
    judge_dir = run_of_tag(exp["judge_tag"], exp["model"])
    judge = load_verdicts(judge_dir)
    check_judge(judge, run_ref(judge_dir), shards, ids)
    first = exp["first_candidates"]
    short = [pid for pid in ids if first != ALL and len(shards["candidates"][pid]) < first]
    if short:
        raise RunConfigError(f"first_candidates is {first}, {len(short)} paper(s) have fewer candidates (the first: {short[0]}, "
                             f"{len(shards['candidates'][short[0]])})")
    n = None if first == ALL else first                              # [:None]: every candidate
    keep = tuple(lab for lab in LABELS if lab in exp["keep"])        # in the labels' own order
    exclude = tuple(f for f in FLAG_MEANING if f in exp["exclude_flags"])
    settings = {"answer_tag": exp["answer_tag"], "shards": exp["shards"], "answer_runs": shards["runs"],
                "judge_tag": exp["judge_tag"], "judge_run": run_ref(judge_dir), "model": exp["model"],
                "pool": shards["settings"]["pool"], "first_candidates": first, "keep": list(keep), "exclude_flags": list(exclude), "list_rule": LIST_RULE,
                "cut_rule": CUT_RULE, "repeat_rule": REPEAT_RULE,
                "n_papers": len(ids),
                **{k: exp[k] for k in OPERATIONAL}}
    run_dir = new_run_dir(STEP, exp["model"], tag or exp["tag"])
    if finished_with_settings(run_dir, settings, ignore=OPERATIONAL, recorded_as=recorded):
        print(f"[{STEP}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, settings, ignore=OPERATIONAL, recorded_as=recorded)
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(exp["file"]),
                   inputs=[file_entry(f) for f in papers_files], upstream_runs=[*shards["runs"], run_ref(judge_dir)])
    jobs = [(pid, [{"text": c["text"], "finish_reason": c["finish_reason"]} for c in shards["candidates"][pid][:n]],
             judge["verdicts"][pid]["labels"][:n], judge["verdicts"][pid]["names"][:n], keep, exclude) for pid in ids]
    if exp["workers"] == 1:
        done = [_one(j) for j in jobs]
    else:
        with Pool(exp["workers"]) as pool:
            done = pool.map(_one, jobs, chunksize=20)                 # in the papers' order
    candidates = [{"paper_id": pid, **r} for pid, rows, _, _ in done for r in rows]
    options = [{"paper_id": pid, **o} for pid, _, opts, _ in done for o in opts]
    flagged = [{"paper_id": pid, **o} for pid, _, _, out in done for o in out]
    compress_jsonl(write_jsonl(run_dir / CANDIDATES_FILE, candidates))
    compress_jsonl(write_jsonl(run_dir / OPTIONS_FILE, options))
    compress_jsonl(write_jsonl(run_dir / FLAGGED_FILE, flagged))
    per_paper = [len(opts) for _, _, opts, _ in done]
    flags = Counter(f for o in [*options, *flagged] for f in o["flags"])
    card = write_run_card(
        run_dir,
        written={"papers": len(done), "candidates": len(candidates), "kept": sum(r["kept"] for r in candidates),
                 "in_an_option": sum(r["option"] is not None for r in candidates), "options": len(options),
                 "options_with_repeats_removed": sum(o["repeats_removed"] > 0 for o in options),
                 "flagged_lists": len(flagged), "papers_with_options": sum(n > 0 for n in per_paper)},
        label_counts=dict(sorted(Counter(r["label"] for r in candidates).items())),
        out_counts=dict(sorted(Counter(r["out"] or "in_an_option" for r in candidates).items())),
        options_per_paper={"min": min(per_paper), "max": max(per_paper), "mean": round(sum(per_paper) / len(per_paper), 3),
                           "papers_by_number": {str(k): v for k, v in sorted(Counter(per_paper).items())}},
        flag_counts={"lists_without_a_flag": sum(not o["flags"] for o in [*options, *flagged]),
                     **{k: flags.get(k, 0) for k in FLAG_MEANING}})
    write_text_atomic(run_dir / "README.md", run_readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    print(json.dumps({"run": str(run_dir), **card["written"], "options_per_paper": {k: card["options_per_paper"][k] for k in ("min", "max", "mean")},
                      "flags": card["flag_counts"]}))
    return run_dir
