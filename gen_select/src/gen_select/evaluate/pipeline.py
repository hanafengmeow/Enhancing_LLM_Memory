"""Step 4 of gen-select, the sampling statistics (gen_select/docs/designdoc.md), CPU only: the greedy answers and every
sample run the experiment file names, each answer scored with the prior work's metrics (scoring.py), each paper's
answers turned into (a) the mean per answer, (b) the pooled list of k answers and (c) the best of k (estimators.py),
then the means over papers per group and bin with bootstrap intervals (summary.py) and the figures (figures.py).

``run_evaluate`` reads the experiment file (every key required), brings each sample run's answers here when they live
on Hugging Face only (common/fetch.py), checks each (complete, the same model, the same papers file, every paper with
n_samples answers), scores the papers in ``workers`` processes (a paper's values do not depend on which process or in
which order: its orders are seeded by its id), writes paper_values.csv.gz through a temporary file, then summary.csv,
contrasts.csv and found.csv, the README, the figures, and completes the run. Not resumable: a stopped run is started again.
"""

from __future__ import annotations

import json
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from shared_core.authorship.papers import load_papers
from shared_core.common.config import ConfigError, path
from shared_core.common.files import sha256_file, stored_path, temp_file_for, write_text_atomic
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, UpstreamError, check_settings, experiment_entry,
                                     file_entry, finished_with_settings, new_run_dir, read_run_card, run_ref, write_run_card)
from shared_core.common.upstream import check_upstream

from ..common.answer_run import INPUTS, complete_run_dir
from ..common.experiment import load_experiment
from ..common.fetch import complete_run_here
from ..sample.results import SAMPLES_FILE, STEP as SAMPLE_STEP, iter_paper_samples
from .estimators import BEST_RULE, ORDER_RULE, POOL_RULE, paper_orders, paper_values
from .figures import draw_figures
from .results import (CONTRASTS_FILE, FOUND_FILE, GREEDY, PAPER_COLUMNS, PAPER_VALUES_FILE, STEP, SUMMARY_FILE, load_found,
                      load_summary, run_readme)
from .scoring import score_paper
from .summary import summarise

KEYS = ("description", "step", "model", "tag", "papers", "greedy_file", "sample_runs", "ks", "n_orders", "seed",
        "n_boot", "ci_level", "groups", "bins", "figure_ks")
CHUNK = 256                                     # papers handed to the worker processes at once (memory, not a result)


def load_evaluate_experiment(name: str | Path) -> dict:
    """The settings of an evaluate experiment file; the lists and the groups checked."""
    exp = load_experiment(name, STEP, KEYS, ("n_orders", "n_boot"))
    f = exp["file"].name
    for key in ("sample_runs", "ks", "figure_ks", "bins"):
        if not isinstance(exp[key], list) or not exp[key] or len(set(map(str, exp[key]))) < len(exp[key]):
            raise ConfigError(f"{f}: {key} must be a non-empty list without repeats, got {exp[key]!r}")
    if any(isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in exp["ks"]) or exp["ks"] != sorted(exp["ks"]):
        raise ConfigError(f"{f}: ks must be increasing integers of at least 1, got {exp['ks']!r}")
    if not set(exp["figure_ks"]) <= set(exp["ks"]):
        raise ConfigError(f"{f}: figure_ks {exp['figure_ks']} must be among ks {exp['ks']}")
    grouped = [b for bins in exp["groups"].values() for b in bins]
    if sorted(grouped) != sorted(exp["bins"]):
        raise ConfigError(f"{f}: the groups must hold every bin of bins once, got {exp['groups']!r}")
    if not 0 < exp["ci_level"] < 1:
        raise ConfigError(f"{f}: ci_level must be between 0 and 1, got {exp['ci_level']!r}")
    return exp


def _greedy_rows(file: Path) -> dict[str, tuple[str, str]]:
    """paper id -> (text, finish reason) of the copied Step 1 greedy answers (their own field names)."""
    out = {}
    with open(file, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["paper_id"] in out:
                raise UpstreamError(f"{file}: paper {r['paper_id']} twice")
            out[r["paper_id"]] = (r["generated_text"], r["finish_reason"])
    return out


def _check_sample_run(ref: str, exp: dict, papers_sha: str) -> dict:
    """The sample run's settings, after checking it is complete (fetched when only its file is missing), of the same
    model and papers file."""
    check_upstream(ref, None)
    run_dir = complete_run_here(ref, SAMPLE_STEP, SAMPLES_FILE)
    s = (read_run_card(run_dir) or {}).get("settings") or {}
    if s.get("model") != exp["model"] or s.get("papers_sha256") != papers_sha:
        raise UpstreamError(f"{ref}: model {s.get('model')!r} and papers {s.get('papers_sha256')!r} differ from "
                            f"{exp['model']!r} and this run's papers file")
    return s


def _paper_task(task: tuple) -> list[dict]:
    """One paper's rows of paper_values (a worker process)."""
    head, paper_id, authors, answers, ks, n_orders, seed = task
    scored = score_paper(authors, answers)
    orders = paper_orders(len(scored), n_orders, seed, paper_id)
    return [{**head, "way": way, "k": k, "paper_id": paper_id, **values}
            for (way, k), values in paper_values(authors, scored, ks, orders).items()]


def _setting_tasks(exp: dict, papers: dict, ref: str, s: dict):
    """The tasks of one sample run, in its paper order; every paper of the papers file exactly once, n_samples each."""
    head = {"setting": f"T={s['temperature']}", "temperature": s["temperature"], "sample_run": ref}
    seen = set()
    for paper_id, rows in iter_paper_samples(ref):
        if paper_id in seen or paper_id not in papers or len(rows) != s["n_samples"]:
            raise UpstreamError(f"{ref}: paper {paper_id} repeated, unknown or with {len(rows)} answers "
                                f"(n_samples {s['n_samples']})")
        seen.add(paper_id)
        yield (head, paper_id, papers[paper_id]["authors"], [(r["text"], r["finish_reason"]) for r in rows],
               exp["ks"], exp["n_orders"], exp["seed"])
    if seen != set(papers):
        raise UpstreamError(f"{ref}: {len(set(papers) - seen)} papers of the papers file have no answers")


def _chunks(it, size: int):
    chunk = []
    for x in it:
        chunk.append(x)
        if len(chunk) == size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def run_evaluate(exp_name: str | Path, tag: str | None = None, workers: int = 1,
                 accept_code_change: str | None = None) -> Path:
    """Step 4's sampling statistics for the experiment file ``exp_name``. Returns the run folder."""
    exp = load_evaluate_experiment(exp_name)
    inputs = path("data").joinpath(*INPUTS)
    papers_file, greedy_file = inputs / exp["papers"], inputs / exp["greedy_file"]
    papers = {p["paper_id"]: p for p in load_papers(papers_file)}
    bins = {p["citation_bin"] for p in papers.values()}
    if bins != set(exp["bins"]):
        raise ConfigError(f"{exp['file'].name}: bins {exp['bins']} are not the papers' bins {sorted(bins)}")
    papers_sha = sha256_file(papers_file)
    sample_settings = {ref: _check_sample_run(ref, exp, papers_sha) for ref in exp["sample_runs"]}
    if len({s["temperature"] for s in sample_settings.values()}) < len(sample_settings):
        raise ConfigError(f"{exp['file'].name}: two sample runs share a temperature (a setting is named by it)")
    greedy = _greedy_rows(greedy_file)
    if set(greedy) != set(papers):
        raise UpstreamError(f"{greedy_file}: its papers are not the papers file's")
    run_dir = new_run_dir(STEP, exp["model"], tag or exp["tag"])
    settings = {k: exp[k] for k in KEYS if k not in ("description", "step", "tag", "sample_runs")}
    settings["sample_runs"] = [{"sample_run": ref, **{k: s.get(k) for k in ("temperature", "top_p", "top_k", "n_samples")}}
                               for ref, s in sample_settings.items()]
    settings.update(order_rule=ORDER_RULE, pool_rule=POOL_RULE, best_rule=BEST_RULE)
    if finished_with_settings(run_dir, settings):
        print(f"[evaluate] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, settings, accept_code_change=accept_code_change)
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(exp["file"]),
                   inputs=[file_entry(papers_file), file_entry(greedy_file),
                           *(file_entry(stored_path(Path(complete_run_here(r, SAMPLE_STEP, SAMPLES_FILE)) / SAMPLES_FILE))
                             for r in exp["sample_runs"])],
                   upstream_runs=list(exp["sample_runs"]))
    out = run_dir / PAPER_VALUES_FILE
    tmp = temp_file_for(out)
    columns, n_rows = list(PAPER_COLUMNS), 0
    head = {"setting": GREEDY, "temperature": 0.0, "sample_run": ""}
    greedy_tasks = ((head, pid, p["authors"], [greedy[pid]], [], 1, exp["seed"]) for pid, p in papers.items())
    with Pool(workers) as pool:
        for i, tasks in enumerate([greedy_tasks, *(_setting_tasks(exp, papers, r, s) for r, s in sample_settings.items())]):
            for chunk in _chunks(tasks, CHUNK):
                rows = [r for paper_rows in pool.map(_paper_task, chunk) for r in paper_rows]
                df = pd.DataFrame(rows)
                df["citation_bin"] = df["paper_id"].map(lambda p: papers[p]["citation_bin"])
                df["k"] = df["k"].astype("Int64")
                df[columns].to_csv(tmp, mode="a" if n_rows else "w", header=not n_rows, index=False)
                n_rows += len(df)
            print(f"[evaluate] setting {i} of {len(sample_settings)} scored: {n_rows} rows so far")
    values = pd.read_csv(tmp, dtype={"paper_id": str, "citation_bin": str})
    expected = len(papers) * (1 + sum(1 + 2 * sum(k <= s["n_samples"] for k in exp["ks"]) for s in sample_settings.values()))
    if len(values) != expected:
        tmp.unlink()
        raise RunConfigError(f"{run_ref(run_dir)}: {len(values)} paper rows, expected {expected}")
    values.to_csv(out, index=False, compression={"method": "gzip", "mtime": 0})
    tmp.unlink()
    summary, contrasts, found = summarise(values, exp["groups"], exp["bins"], exp["n_boot"], exp["seed"], exp["ci_level"])
    summary.to_csv(run_dir / SUMMARY_FILE, index=False)
    contrasts.to_csv(run_dir / CONTRASTS_FILE, index=False)
    found.to_csv(run_dir / FOUND_FILE, index=False)
    draw_figures(run_dir, load_summary(run_dir), load_found(run_dir), settings)
    card = write_run_card(run_dir, written={STEP: len(values), "summary": len(summary), "contrasts": len(contrasts),
                                            "found": len(found)})
    write_text_atomic(run_dir / "README.md", run_readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    print(f"[evaluate] {run_ref(run_dir)} complete: {len(values)} paper rows, {len(summary)} summary rows")
    return run_dir


def redraw_figures(ref: str | Path) -> list[Path]:
    """The figures of a complete evaluate run drawn again from its summary.csv and found.csv and its settings."""
    run_dir = complete_run_dir(ref, STEP, SUMMARY_FILE)
    settings = (read_run_card(run_dir) or {}).get("settings") or {}
    return draw_figures(run_dir, load_summary(run_dir), load_found(run_dir), settings)
