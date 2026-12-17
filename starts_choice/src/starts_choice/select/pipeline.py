"""The select step (docs/discussions/codex/design/2026-12-16_name_selection_ab.md 7.1, 7.3, 7.5), ``run_select``: the
recognition scores of a pool's spellings -> per paper every spelling with score >= tau (scheme B: and a vote), tau fitted
on the tune part only (calibration.py: 5 folds by author block, out of fold on tune, refitted on all of tune, frozen for
build and test), each selection written as the answer text the score analysis reads (adapter.py). CPU only.

The scores come from a recognize run through recognize.results.load_scores (``--scores``), or, as the same-pool control,
from the people run itself: an option's score is its ``candidates`` / K (``--frequency``). The pool is bound through
common.pool_binding.bind_people_pool; the greedy answer whose made-up names are the budget through
common.greedy.greedy_baseline. The fit reads the true authors of the tune papers only (M and H by the core's
shared_core.authorship.metrics.answers.score_answer on the adapter's text).

Refused before anything is written: an experiment file with a key missing or unknown or a value out of range; no
source or two; a recognize run of other input files (sha256), of a K other than the pool's, or whose scores do not
cover exactly the options of every paper (a confirmed empty pool has none); no tune paper; a pool the binding refuses;
greedy answer runs that do not fit; a complete run of the same name with other settings.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml
from shared_core.authorship.metrics.answers import score_answer
from shared_core.common.config import ConfigError, check_keys, path, runs_dir
from shared_core.common.files import sha256_file, write_text_atomic
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, UpstreamError, check_settings, experiment_entry,
                                     file_entry, finished_with_settings, model_slug, new_run_dir, read_run_card,
                                     resolve_run, run_id, run_ref, write_run_card)
from shared_core.recognition.selection import threshold

from ..answer.results import load_inputs
from ..common.greedy import greedy_baseline
from ..common.pool_binding import bind_people_pool, pool_k
from ..lists.results import complete_run_dir as lists_run_dir
from ..people.results import complete_run_dir as people_run_dir
from ..recognize.results import load_scores
from .adapter import joined_count, read_back
from .calibration import block_folds, calibrate, paper_curve
from .results import FREQUENCY, STEP, run_readme, write_predictions

FOLDER = Path(__file__).resolve().parents[3]                 # starts_choice/
EXPERIMENTS_DIR = FOLDER / "config" / "experiments"
KEYS = ("description", "step", "tag", "papers", "policy", "folds", "fold_seed", "h_at_most")
POLICIES = ("threshold",)                     # papers: every spelling with score >= tau (PopQA's top1 is popqa's)
BUDGETS = ("greedy",)                         # H <= the greedy answer's H on the same papers
TUNE = "tune"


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
    for k in ("description", "tag"):
        if not isinstance(exp[k], str) or not exp[k].strip():
            raise ConfigError(f"{file.name}: {k} must be non-empty text")
    files = exp["papers"]
    if not (isinstance(files, list) and files and all(isinstance(f, str) and f.strip() for f in files) and len(set(files)) == len(files)):
        raise ConfigError(f"{file.name}: papers must be a list of different file names of data/inputs/")
    if isinstance(exp["folds"], bool) or not isinstance(exp["folds"], int) or exp["folds"] < 2:
        raise ConfigError(f"{file.name}: folds must be a whole number, at least 2")
    if isinstance(exp["fold_seed"], bool) or not isinstance(exp["fold_seed"], int):
        raise ConfigError(f"{file.name}: fold_seed must be a whole number")
    if exp["policy"] not in POLICIES:
        raise ConfigError(f"{file.name}: policy must be one of {POLICIES}")
    if exp["h_at_most"] not in BUDGETS:
        raise ConfigError(f"{file.name}: h_at_most must be one of {BUDGETS}")
    return {**exp, "file": file}


def scores_of(ref: str, shards: int) -> dict:
    """A recognize run's scores (recognize.results.load_scores): ``{"runs", "model", "method", "k", "pool_run",
    "papers_sha256", "scores": {paper: {option: score}}, "votes": {paper: {option: votes}} or None (binary)}``. A
    candidate twice is refused (UpstreamError)."""
    got = load_scores(ref, shards)
    s = got["card"]["settings"]
    scores: dict[str, dict[int, float]] = {}
    votes: dict[str, dict[int, int]] = {}
    for r in got["rows"]:
        mine = scores.setdefault(r["question_id"], {})
        if r["candidate_id"] in mine:
            raise UpstreamError(f"{ref}: paper {r['question_id']}, option {r['candidate_id']} is scored twice")
        mine[r["candidate_id"]] = r["score"]
        votes.setdefault(r["question_id"], {})[r["candidate_id"]] = r["votes"]
    has_votes = {v is not None for opts in votes.values() for v in opts.values()}
    if len(has_votes) > 1:
        raise UpstreamError(f"{ref}: some rows have votes, some none")
    return {"runs": list(got["runs"]), **{k: s[k] for k in ("model", "method", "k", "pool_run", "papers_sha256")},
            "scores": scores, "votes": votes if has_votes == {True} else None}


def lists_card_of(pool: dict) -> dict:
    """The run.json of the lists run behind a bound people pool (its settings name it)."""
    return read_run_card(lists_run_dir(pool["card"]["settings"]["lists_run"]))


def frequency_scores(ref: str, pool: dict) -> dict:
    """The same-pool frequency control (design 7.5) in the form of ``scores_of``: an option's score is the number of
    candidates that wrote that exact spelling (people's ``candidates``) / K; no votes, no recognize run."""
    card = pool["card"]
    k = pool_k(lists_card_of(pool))
    return {"runs": [], "model": card["settings"]["model"], "method": FREQUENCY, "k": k, "pool_run": ref,
            "papers_sha256": [e["sha256"] for e in card.get("inputs", [])], "votes": None,
            "scores": {pid: {o["option"]: o["candidates"] / k for o in rows} for pid, rows in pool["options"].items()}}


def check_cover(got: dict, pool: dict, ids: list[str]) -> None:
    """Refuse (UpstreamError) scores that do not hold exactly one score (and vote) per option of every paper, none for
    a confirmed empty pool, and no paper outside the input files."""
    empty = set(pool["empty"])
    extra = sorted(set(got["scores"]) - set(ids))
    if extra:
        raise UpstreamError(f"scores for papers {extra[:5]} that are not in the input files")
    for pid in ids:
        options = {o["option"] for o in pool["options"].get(pid, [])}
        have = set(got["scores"].get(pid, {}))
        if pid in empty and have:
            raise UpstreamError(f"paper {pid}: a confirmed empty pool with scores for options {sorted(have)[:5]}")
        if pid not in empty and (not options or have != options):
            raise UpstreamError(f"paper {pid}: scores for options {sorted(have)[:5]}..., its pool holds {sorted(options)[:5]}...")
        if got["votes"] is not None and set(got["votes"].get(pid, {})) != have:
            raise UpstreamError(f"paper {pid}: votes for other options than the scores")


def pool_reading(pool: dict, ids: list[str]) -> dict:
    """The preflight before the fit (recorded, never refused): every paper's whole pool joined as one answer and read;
    ``{"papers": papers read, "differ": [{"paper_id", "options", "names_read"}]}`` for the pools read as another number
    of names than they have options, so that a selection of such a pool, which the adapter refuses, is visible up front."""
    differ = []
    for pid in ids:
        options = pool["options"].get(pid, [])
        n = joined_count(options) if options else 0
        if n != len(options):
            differ.append({"paper_id": pid, "options": len(options), "names_read": n})
    return {"papers": len(ids), "differ": differ}


def source_tag(ref: str, model: str) -> str:
    """The recognize run's tag: its run id without the date and the model (``binary-k8-v1``)."""
    name = Path(ref).name
    m = re.fullmatch(rf"\d{{4}}-\d{{2}}-\d{{2}}_{re.escape(model_slug(model))}_(.+)", name)
    if not m:
        raise UpstreamError(f"{ref}: not a run id <date>_{model_slug(model)}_<tag>")
    return re.sub(r"-s\d+of\d+$", "", m.group(1))


def run_select(exp_name: str | Path, scores: str | None = None, shards: int | None = None, frequency: str | None = None,
               tag: str | None = None) -> Path:
    """The select run of an experiment file on one source of scores; returns its folder."""
    exp = load_experiment(exp_name)
    if (scores is None) == (frequency is None) or (scores is not None and shards is None):
        raise ValueError("one source of scores: a recognize run (scores and shards) or a people run (frequency)")
    files = [path("data") / "inputs" / f for f in exp["papers"]]
    papers = load_inputs(files)
    ids, sha = [p["paper_id"] for p in papers], [sha256_file(f) for f in files]
    if not any(p["part"] == TUNE for p in papers):
        raise RunConfigError(f"the input files {exp['papers']} hold no tune paper: tau is fitted on the tune part only")
    if scores is not None:
        got = scores_of(scores, shards)
        pool = bind_people_pool(got["pool_run"], got["model"], files, ids)
        if got["papers_sha256"] != sha:
            raise UpstreamError(f"{scores} read input files with the sha256 {[x[:8] for x in got['papers_sha256']]}, the "
                                f"input files read here have {[x[:8] for x in sha]}")
        own_k = pool_k(lists_card_of(pool))
        if got["k"] != own_k:
            raise UpstreamError(f"{scores} scored a pool of K {got['k']}, {got['pool_run']} holds the first {own_k} starts")
        source = source_tag(scores, got["model"])
    else:
        model = read_run_card(people_run_dir(frequency))["settings"]["model"]
        pool = bind_people_pool(frequency, model, files, ids)
        got = frequency_scores(run_ref(resolve_run(frequency)), pool)
        source = f"{FREQUENCY}-k{got['k']}"
    check_cover(got, pool, ids)
    model = got["model"]
    papers, greedy_source = greedy_baseline(model, lists_card_of(pool), papers, sha)
    settings = {"model": model, "method": got["method"], "k": got["k"], "score_runs": got["runs"], "pool_run": got["pool_run"],
                "papers_sha256": sha, "greedy_source": greedy_source, "policy": exp["policy"], "folds": exp["folds"],
                "fold_seed": exp["fold_seed"], "h_at_most": exp["h_at_most"], "n_papers": len(papers)}
    name = f"{source}-{tag or exp['tag']}"
    existing = runs_dir(STEP) / run_id(model, name)
    if existing.is_dir() and finished_with_settings(existing, settings):
        print(f"[{STEP}] {run_ref(existing)} is complete with these settings: nothing to do")
        return existing
    reading = pool_reading(pool, ids)
    print(f"[{STEP}] pools read as another number of names than options: {len(reading['differ'])} papers {reading['differ'][:3]}")
    rows, calibration = select_all(papers, pool, got, exp)
    run_dir = new_run_dir(STEP, model, name)
    check_settings(run_dir, settings)
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(exp["file"]),
                   inputs=[file_entry(f) for f in files], upstream_runs=[*got["runs"], got["pool_run"]])
    write_predictions(run_dir, rows)
    card = write_run_card(run_dir, calibration={k: v for k, v in calibration.items() if k != "oof"}, pool_reading=reading,
                          written={"papers": len(rows), "selected": sum(len(r["selected"]) for r in rows),
                                   "changed": sum(len(r["changed"]) for r in rows),
                                   "empty_pools": len(pool["empty"])})
    write_text_atomic(run_dir / "README.md", run_readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    print(json.dumps({"run": str(run_dir), "tau": calibration["tau"], **card["written"]}))
    return run_dir


def select_all(papers: list[dict], pool: dict, got: dict, exp: dict) -> tuple[list[dict], dict]:
    """``(one prediction row per paper, the calibration)``: the curves and the greedy H of the tune papers only (the
    only true authors read), the fit, then every paper's selection under its tau."""
    options = {p["paper_id"]: pool["options"].get(p["paper_id"], []) for p in papers}
    votes = got["votes"]
    tune = [p for p in papers if p["part"] == TUNE]

    def outcome(p: dict):
        def m_h(selected: list[int]) -> tuple[int, int]:
            s = score_answer(p["gold"]["authors"], read_back(p["paper_id"], options[p["paper_id"]], selected)["text"], "stop")
            return s["m"], s["h"]
        return m_h
    curves = {p["paper_id"]: paper_curve(got["scores"].get(p["paper_id"], {}), None if votes is None else votes.get(p["paper_id"], {}),
                                         outcome(p)) for p in tune}
    greedy_h = {p["paper_id"]: score_answer(p["gold"]["authors"], p["greedy_text"], p["greedy_finish"])["h"] for p in tune}
    folds = block_folds({p["paper_id"]: p["block_id"] for p in tune}, exp["folds"], exp["fold_seed"])
    calibration = calibrate(curves, greedy_h, folds)
    rows = []
    for p in papers:
        pid = p["paper_id"]
        held = calibration["oof"].get(pid)
        tau = held["tau"] if held else calibration["tau"]
        scores = got["scores"].get(pid, {})
        selected = threshold(scores, tau, None if votes is None else votes.get(pid, {}))
        back = read_back(pid, options[pid], selected)
        chosen = set(selected)
        rows.append({"paper_id": pid, "part": p["part"], "block_id": p["block_id"], "fold": held["fold"] if held else None,
                     "tau": tau, "n_options": len(options[pid]), "selected": selected,
                     "names": [o["text"] for o in options[pid] if o["option"] in chosen], "text": back["text"],
                     "changed": back["changed"]})
    return rows, calibration
