"""The tune step of BiPO (bipo/docs/designdoc.md): answers to the open question on the tune papers under every setting
of settings.plan (the unpushed baseline, a train run's vectors of the compared epochs at each strength, the random
controls of each strength), then a CPU summary.

Three commands (scripts/tune/):
- ``run_tune``: the answers run, written one batch at a time and resumable by batch
  (shared_core.common.answer_runs.batches: a batch is one setting on a fixed group of papers; a batch a killed task left
  half-written is removed and answered again; greedy decoding, so a resumed run writes the rows an uninterrupted one
  would). With ``--shard K/N`` it answers papers K, K+N, ... into ``<tag>.shard<K>of<N>/`` (shared_core.common.shards);
  every setting of a shard, the baseline among them, is answered in that shard's job with the same batches of papers.
- ``merge_tune``: the shards merged into the run later commands read (answer_runs.shard_merge), CPU.
- ``summarize_tune``: the summary run ``<answers run>-summary`` (summary.summarize), CPU.

The papers are read from a copy of CAA-2's pairs file on the experiment's part (its question text, true authors, group
and author block); the vectors from the train run through train.results.

The step answers on either part of the split, as CAA's steer stage does (experiment key ``part``). ``part: tune`` compares
settings. ``part: test`` confirms one: the experiment names exactly one epoch and one strength, runs on every paper of
the file, takes no ``--limit``, and the same vector at the same strength is never answered twice on the same test
papers (``check_test_part``: a complete run of another name that holds it refuses the run), as CAA's test rule
(docs/experiment_design.md step 7). The papers file is checked against the split (experiment key ``split``, a copy of
the split's table): every row is of the experiment's part there, and on the test part the file holds every test paper
of the split, no fewer. A run card written before the part and the split were recorded is read as a tune run on
today's split (``recorded``).
"""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd
import yaml
from shared_core.common.answer_runs.batches import append_batches, count_rows, plan_batches
from shared_core.common.answer_runs.shard_merge import check_shard_count, merge_shards
from shared_core.common.config import ConfigError, check_keys, model_spec, path
from shared_core.common.files import read_jsonl, sha256_file, write_text_atomic
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, check_settings, default_tag, experiment_entry,
                                     file_entry, finished_with_settings, new_run_dir, read_run_card, run_ref,
                                     write_run_card)
from shared_core.common.shards import SHARD_FIELD, plain_name, shard_card, shard_tag, take_shard
from shared_core.llm.loading import IDENTITY_KEYS, load_model, model_identity

from ..train import results as train_results
from .answers import PAPER_COLUMNS, POSITION, answer_rows
from .results import (ANSWER_COLUMNS, ANSWERS_FILE, KIND_ANSWERS, KIND_SUMMARY, STEP, SUMMARY_FILE, SUMMARY_SUFFIX,
                      complete_run_dir, load_answers, run_readme)
from .settings import Setting, plan, push, resolve_epochs
from .summary import summarize

FOLDER = Path(__file__).resolve().parents[3]                 # bipo/
EXPERIMENTS_DIR = FOLDER / "config" / "experiments"
KEYS = ("description", "step", "part", "model", "tag", "train_run", "papers", "split", "groups", "epochs", "reference_epoch",
        "multipliers", "n_random", "batch_size", "max_new_tokens")
TUNE_PART, TEST_PART = "tune", "test"                          # the experiment's part of the split
TEST_SETTING = ("train_run", "epochs", "multipliers", "split_sha256")    # what makes two test runs the same setting
PAPER_FIELDS = ("x_text", "authors", "part", *PAPER_COLUMNS)   # what a paper's row of the pairs file must hold


def experiment_file(name: str | Path) -> Path:
    p = Path(name)
    if p.is_file():
        return p.resolve()
    if (EXPERIMENTS_DIR / p).is_file():           # a name, or <sub-folder>/<name> (all_build/: user, 2026-11-17)
        return EXPERIMENTS_DIR / p
    raise ConfigError(f"no experiment file {name} (nor {EXPERIMENTS_DIR / p})")


def load_experiment(name: str | Path) -> dict:
    """Every key of KEYS present and none other (no default in code), each checked; returns them with ``file``."""
    file = experiment_file(name)
    exp = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    check_keys(exp, KEYS, file.name)
    missing = [k for k in KEYS if k not in exp]
    if missing:
        raise ConfigError(f"{file.name}: missing keys {missing} (every key is required)")
    if exp["step"] != STEP:
        raise ConfigError(f"{file.name}: step is {exp['step']!r}, this is the {STEP!r} step")
    if exp["groups"] is not None and not (isinstance(exp["groups"], list) and exp["groups"]):
        raise ConfigError(f"{file.name}: groups must be null (every group) or a non-empty list")
    for k in ("epochs", "multipliers"):
        if not (isinstance(exp[k], list) and exp[k]):
            raise ConfigError(f"{file.name}: {k} must be a non-empty list")
    if not all(isinstance(m, (int, float)) and not isinstance(m, bool) and m > 0 for m in exp["multipliers"]):
        raise ConfigError(f"{file.name}: multipliers must be numbers above 0")
    if exp["part"] not in (TUNE_PART, TEST_PART):
        raise ConfigError(f"{file.name}: part is {exp['part']!r}; it is {TUNE_PART!r} or {TEST_PART!r}")
    if exp["part"] == TEST_PART:
        one_epoch = len(exp["epochs"]) == 1 and isinstance(exp["epochs"][0], int) and not isinstance(exp["epochs"][0], bool)
        if not one_epoch or len(exp["multipliers"]) != 1 or exp["groups"] is not None:
            raise ConfigError(f"{file.name}: the test part takes exactly one epoch (a number), one multiplier and every "
                              f"group (groups: null); it has epochs {exp['epochs']}, multipliers {exp['multipliers']}, "
                              f"groups {exp['groups']}")
    for k in ("reference_epoch", "n_random", "batch_size", "max_new_tokens"):
        if not isinstance(exp[k], int) or isinstance(exp[k], bool) or exp[k] < 1:
            raise ConfigError(f"{file.name}: {k} must be a whole number, at least 1")
    model_spec(exp["model"])
    return {**exp, "file": file}


def load_papers(file: Path, groups: list[str] | None, part: str, split_file: Path) -> list[dict]:
    """The file's papers of the asked groups (null: all), in file order; a row without a field of PAPER_FIELDS, a paper
    twice, a group the file lacks and an empty selection are refused. Against the split's table (paper_id, part): a row
    of another part than ``part``, in the file or in the split, is refused, and on the test part so is a file that
    lacks a test paper of the split."""
    rows, seen = read_jsonl(file), set()
    with open(split_file, newline="", encoding="utf-8") as f:
        split_part = {r["paper_id"]: r["part"] for r in csv.DictReader(f)}
    for r in rows:
        missing = [c for c in PAPER_FIELDS if c not in r]
        if missing:
            raise RunConfigError(f"{file}: the row of paper {r.get('paper_id')!r} lacks {missing}")
        if r["paper_id"] in seen:
            raise RunConfigError(f"{file}: paper {r['paper_id']} has two rows")
        seen.add(r["paper_id"])
        if r["part"] != part or split_part.get(r["paper_id"]) != part:
            raise RunConfigError(f"{file}: paper {r['paper_id']} is of part {r['part']!r} in the file and "
                                 f"{split_part.get(r['paper_id'])!r} in {split_file.name}; this run is on the {part!r} part")
    if part == TEST_PART:
        absent = sorted(p for p, q in split_part.items() if q == TEST_PART and p not in seen)
        if absent:
            raise RunConfigError(f"{file} holds {len(seen)} of the {len(seen) + len(absent)} test papers of {split_file.name} "
                                 f"(first absent: {absent[0]}): a test run answers every paper of the test part")
    unknown = sorted(set(groups or []) - {r["group"] for r in rows})
    if unknown:
        raise RunConfigError(f"{file} has no group {unknown}; it has {sorted({r['group'] for r in rows})}")
    out = [r for r in rows if groups is None or r["group"] in groups]
    if not out:
        raise RunConfigError(f"{file}: no paper of groups {groups}")
    return out


def train_vectors(exp: dict) -> tuple[dict, list[int], dict, float]:
    """``(the train run's card, the epochs compared, {epoch: vector}, the reference length)`` of the experiment's train
    run (complete, the same model; its vectors read through train.results)."""
    card = read_run_card(train_results.complete_run_dir(exp["train_run"]))
    ts = card["settings"]
    if ts["model"] != exp["model"]:
        raise RunConfigError(f"{exp['train_run']} was trained on {ts['model']}, this run asks {exp['model']}")
    try:
        epochs = resolve_epochs(exp["epochs"], card["best_epoch"], ts["epochs"])
        resolve_epochs([exp["reference_epoch"]], card["best_epoch"], ts["epochs"])
    except ValueError as e:
        raise ConfigError(str(e)) from None
    vectors = {e: train_results.load_vector(exp["train_run"], e)["vector"] for e in epochs}
    reference = float(train_results.load_vector(exp["train_run"], exp["reference_epoch"])["vector"].float().norm())
    return card, epochs, vectors, reference


def recorded(split_file: Path):
    """How a stored card's settings are read: one written before the part and the split were recorded (the first tune
    runs, 2026-11-13) is a tune run on today's split; its papers file's hash is compared as always."""
    return lambda stored: {"part": TUNE_PART, "split_file": file_entry(split_file)["file"],
                           "split_sha256": sha256_file(split_file), **stored}


def run_settings(exp: dict, papers_file: Path, split_file: Path, n_papers: int, limit, card: dict, epochs: list[int],
                 reference: float) -> dict:
    """The settings an answers run records (all but its shard and the model identity)."""
    return {"kind": KIND_ANSWERS, "part": exp["part"], "model": exp["model"], "train_run": exp["train_run"],
            "layer": card["settings"]["layer"], "version": card["settings"]["version"], "position": POSITION,
            "epochs": epochs, "best_epoch": card["best_epoch"], "reference_epoch": exp["reference_epoch"],
            "reference_norm": reference, "multipliers": list(exp["multipliers"]), "n_random": exp["n_random"],
            "batch_size": exp["batch_size"], "max_new_tokens": exp["max_new_tokens"], "groups": exp["groups"],
            "papers_file": file_entry(papers_file)["file"], "papers_sha256": sha256_file(papers_file),
            "split_file": file_entry(split_file)["file"], "split_sha256": sha256_file(split_file), "limit": limit,
            "n_papers": n_papers}


def prepare(exp_name, limit, tag):
    """The pieces every command of an experiment needs: the experiment, the papers file, the split's table and the
    papers, the run tag, the train run's card, epochs, vectors and reference length."""
    exp = load_experiment(exp_name)
    if exp["part"] == TEST_PART and limit is not None:
        raise ConfigError(f"{exp['file'].name}: the test part takes no --limit (try the command on the tune part)")
    papers_file, split_file = path("data") / "inputs" / exp["papers"], path("data") / "inputs" / exp["split"]
    papers = load_papers(papers_file, exp["groups"], exp["part"], split_file)
    suffix = "" if limit is None else f"-{default_tag(limit)}"      # default_tag refuses a limit below 1
    papers = papers if limit is None else papers[:limit]
    run_tag = (tag or exp["tag"]) + suffix
    return exp, papers_file, split_file, papers, run_tag, *train_vectors(exp)


def check_test_part(run_dir: Path, settings: dict) -> None:
    """Refuses a test-part run whose setting (TEST_SETTING: the train run, the epoch, the strength, the split's
    table) a complete answers run of another name already holds; the run's own folder and its shards may go on."""
    if settings["part"] != TEST_PART:
        return
    for d in sorted(p for p in run_dir.parent.glob("*") if p.is_dir()):
        card = read_run_card(d) or {}
        s = card.get("settings") or {}
        held = card.get("status") == COMPLETE and s.get("kind") == KIND_ANSWERS \
            and s.get("part") == TEST_PART and all(s.get(k) == settings[k] for k in TEST_SETTING)
        if held and plain_name(d.name) != plain_name(run_dir.name):
            if not any(run_dir.iterdir()):
                run_dir.rmdir()                                    # the folder made for this run: a refusal leaves none
            raise RunConfigError(f"{run_ref(d)} already answered this setting on these test papers "
                                 f"({ {k: settings[k] for k in TEST_SETTING[:3]} }): a setting is run once on the test part")


def run_tune(exp_name: str | Path, shard: tuple[int, int] | None = None, limit: int | None = None,
             tag: str | None = None, accept_code_change: str | None = None, model=None, tokenizer=None) -> Path:
    """The answers run of an experiment file, or one shard of it (module docstring); the same command on a complete
    run does nothing, on a stopped one it answers the batches still missing. Returns the run folder."""
    exp, papers_file, split_file, all_papers, run_tag, card, epochs, vectors, reference = prepare(exp_name, limit, tag)
    papers = take_shard(all_papers, shard)
    settings_list = plan(epochs, exp["multipliers"], exp["n_random"])
    run_dir = new_run_dir(STEP, exp["model"], shard_tag(run_tag, shard))
    settings = {**run_settings(exp, papers_file, split_file, len(papers), limit, card, epochs, reference),
                SHARD_FIELD: shard_card(shard)}
    if finished_with_settings(run_dir, settings, ignore=IDENTITY_KEYS, recorded_as=recorded(split_file)):
        print(f"[{STEP}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_test_part(run_dir, settings)
    check_settings(run_dir, settings, ignore=IDENTITY_KEYS, accept_code_change=accept_code_change,
                   recorded_as=recorded(split_file))
    if model is None:
        model, tokenizer = load_model(model_spec(exp["model"])["hf_id"])
    identity = model_identity(model, tokenizer)
    stored = (read_run_card(run_dir) or {}).get("settings") or {}
    changed = [k for k in IDENTITY_KEYS if k in stored and stored[k] != identity[k]]
    if changed:
        raise ConfigError(f"{run_ref(run_dir)} was begun with other {changed}: use a new --tag")
    expected = {STEP: len(settings_list) * len(papers)}
    write_run_card(run_dir, status=STARTED, settings={**settings, **identity}, **experiment_entry(exp["file"]),
                   inputs=[file_entry(papers_file), file_entry(split_file)], expected=expected,
                   upstream_runs=[exp["train_run"]])
    layer, n_layers = card["settings"]["layer"], len(model.model.layers)
    by_id = {s.id: s for s in settings_list}
    batches = [b for s in settings_list for b in plan_batches([(s.id, p) for p in papers], exp["batch_size"])]

    def answer(index: int, batch: list) -> list[dict]:
        setting = by_id[batch[0][0]]
        rows = answer_rows(model, tokenizer, setting.id, [p for _, p in batch], push(setting, vectors, reference, layer, n_layers),
                           layer, exp["batch_size"], exp["max_new_tokens"])
        return [{**r, "batch_index": index} for r in rows]

    out = run_dir / ANSWERS_FILE
    append_batches(out, batches, key_of=lambda it: (it[0], it[1]["paper_id"]), answer=answer, label=STEP,
                   columns=ANSWER_COLUMNS, row_key=lambda r: (r["setting"], r["paper_id"]))
    written = {STEP: count_rows(out)}
    if written != expected:
        raise RuntimeError(f"{run_ref(run_dir)}: {written} rows written, {expected} expected; not complete")
    done = write_run_card(run_dir, written=written)
    write_text_atomic(run_dir / "README.md", run_readme({**done, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    print(f"[{STEP}] {run_ref(run_dir)} complete: {written}")
    return run_dir


def merge_tune(exp_name: str | Path, n: int, limit: int | None = None, tag: str | None = None) -> Path:
    """The ``n`` shards of an experiment's answers run merged into ``<date>_<model>_<tag>/`` (CPU)."""
    check_shard_count(n)                                       # before the folder is made: a refusal leaves none
    exp, papers_file, split_file, papers, run_tag, card, epochs, _, reference = prepare(exp_name, limit, tag)
    settings = run_settings(exp, papers_file, split_file, len(papers), limit, card, epochs, reference)
    n_settings = len(plan(epochs, exp["multipliers"], exp["n_random"]))
    return merge_shards(STEP, new_run_dir(STEP, exp["model"], run_tag), settings, papers, papers_file, exp["file"], n,
                        n_settings, ANSWERS_FILE, False, run_readme)


def summarize_tune(answers_run: str) -> Path:
    """The summary run of a whole, complete answers run: ``<its folder>-summary/summary.csv`` (CPU)."""
    answers = load_answers(answers_run)
    source = complete_run_dir(answers_run)
    s = read_run_card(source)["settings"]
    date, _, rest = source.name.partition("_")
    run_dir = new_run_dir(STEP, s["model"], rest.split("_", 1)[1] + SUMMARY_SUFFIX, date=date)
    settings = {"kind": KIND_SUMMARY, "model": s["model"], "answers_run": run_ref(source),
                "answers_sha256": sha256_file(source / ANSWERS_FILE)}
    if finished_with_settings(run_dir, settings):
        print(f"[{STEP}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, settings)
    write_run_card(run_dir, status=STARTED, settings=settings, inputs=[], upstream_runs=[run_ref(source)])
    plan_list: list[Setting] = plan(s["epochs"], s["multipliers"], s["n_random"])
    summarize(pd.DataFrame(answers), plan_list).to_csv(run_dir / SUMMARY_FILE, index=False)
    card = write_run_card(run_dir, written={"settings": len(plan_list) - 1})
    write_text_atomic(run_dir / "README.md", run_readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    print(f"[{STEP}] {run_ref(run_dir)} complete")
    return run_dir
