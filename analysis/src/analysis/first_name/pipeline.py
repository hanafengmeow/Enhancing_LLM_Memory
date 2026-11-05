"""The first_name analysis (README.md), CPU only: for every paper, the first names the model wrote in gen-select's
sampled answers with their probabilities (spans.py), matched to the true authors by the panel's scorer, against the first
name of CAA's Step 1 greedy answer; the chain question on the greedy answers (chain.py); and the summary per group and
citation bin.

``run_first_name`` reads the experiment file (every key required), the copied inputs (papers, greedy answers, labels:
analysis/data/inputs/), the sample run through gen-select's own loader inside ``reading`` (common/experiment.py), writes
the four tables (results.py) and completes the run.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from gen_select.sample.results import SAMPLES_FILE, iter_paper_samples
from shared_core.authorship.metrics.panel import panel
from shared_core.authorship.papers import load_papers
from shared_core.common.config import ConfigError, model_spec, path
from shared_core.common.files import read_jsonl, stored_path, write_text_atomic
from shared_core.common.runs import (COMPLETE, RunConfigError, STARTED, UpstreamError, check_settings, experiment_entry,
                                     file_entry, finished_with_settings, new_run_dir, read_run_card, run_ref, write_run_card)
from shared_core.common.upstream import check_upstream

from ..common.experiment import load_experiment, reading, sibling_folder
from . import chain, spans
from .results import (ALL_BINS, CHAIN_BINS_FILE, CHAIN_COLUMNS, CHAIN_FILE, GREEDY_FIELDS, LABEL_FIELDS, PAPER_COLUMNS,
                      PAPERS_FILE, STEP, SUMMARY_COLUMNS, SUMMARY_FILE, run_readme, write_table)

KEYS = ("description", "step", "model", "tag", "sample_folder", "sample_run", "greedy_answers", "labels", "papers",
        "n_boot", "seed")
LN10 = math.log(10)
RATIO_SHARES = {"share_ratio_ge_half": math.log10(0.5), "share_ratio_ge_tenth": -1.0, "share_ratio_ge_hundredth": -2.0}
RATIO_QUANTILES = {"ratio_q10": 10, "ratio_q25": 25, "ratio_q50": 50, "ratio_q75": 75, "ratio_q90": 90}


def load_first_name_experiment(name: str | Path) -> dict:
    """The settings of a first_name experiment file; ``sample_folder`` another registered experiment, ``seed`` an integer
    of at least 0."""
    exp = load_experiment(name, STEP, KEYS, ("n_boot",))
    if isinstance(exp["seed"], bool) or not isinstance(exp["seed"], int) or exp["seed"] < 0:
        raise ConfigError(f"{exp['file'].name}: seed must be an integer of at least 0")
    sibling_folder(exp["sample_folder"])
    return exp


def load_tokenizer(model: str):
    """The tokenizer of a models.yaml key (the model itself is never loaded here)."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_spec(model)["hf_id"])


def load_inputs(exp: dict) -> tuple[dict, dict, dict, list[dict]]:
    """(papers, labels, greedy rows), each by paper id, and the run.json entries of the three files; every paper must
    have one label row and one greedy row (UpstreamError), a greedy row every GREEDY_FIELDS, a label row every LABEL_FIELDS."""
    inputs = path("data") / "inputs"
    files = {k: inputs / exp[k] for k in ("papers", "greedy_answers", "labels")}
    missing = [str(f) for f in files.values() if not f.is_file()]
    if missing:
        raise ConfigError(f"input files missing: {missing} (analysis/data/inputs/manifest.csv names their sources)")
    papers = {p["paper_id"]: p for p in load_papers(files["papers"])}
    lab = pd.read_csv(files["labels"], dtype=str)
    if not set(LABEL_FIELDS) <= set(lab.columns):
        raise UpstreamError(f"{files['labels'].name} lacks {sorted(set(LABEL_FIELDS) - set(lab.columns))}")
    labels = {r["paper_id"]: {k: r[k] for k in LABEL_FIELDS} for r in lab.to_dict("records")}
    greedy = {}
    for row in read_jsonl(files["greedy_answers"]):
        if not set(GREEDY_FIELDS) <= set(row):
            raise UpstreamError(f"{files['greedy_answers'].name}: a row lacks {sorted(set(GREEDY_FIELDS) - set(row))}")
        if row["paper_id"] in greedy:
            raise UpstreamError(f"{files['greedy_answers'].name}: paper {row['paper_id']} twice")
        greedy[row["paper_id"]] = row
    without = [pid for pid in papers if pid not in labels or pid not in greedy]
    if without:
        raise UpstreamError(f"{len(without)} papers have no label row or no greedy row (first: {without[0]})")
    return papers, labels, greedy, [file_entry(f) for f in files.values()]


def logsumexp(values: list[float]) -> float | None:
    """The natural log of the sum of exp(values); None for no values."""
    if not values:
        return None
    m = max(values)
    return m + math.log(math.fsum(math.exp(v - m) for v in values))


def paper_row(paper: dict, label: dict, greedy_row: dict, samples: list[dict], tokenizer) -> dict:
    """One row of papers.csv (results.PAPER_COLUMNS) from the paper's sampled answers and its greedy answer."""
    counts = dict.fromkeys(spans.REASONS, 0)
    firsts: dict[str, dict] = {}          # segment -> {"paths": {token ids: [log p of each sample that wrote them]}, "count"}
    for s in samples:
        first, reason = spans.first_name_of(s, tokenizer)
        if first is None:
            counts[reason] += 1
            continue
        d = firsts.setdefault(first["segment"], {"paths": {}, "count": 0})
        d["paths"].setdefault(first["tokens"], []).append(first["logp"])
        d["count"] += 1
    distinct = []
    for segment, d in firsts.items():
        scored = panel(paper["authors"], segment)
        # one text can be written by several token sequences (sampling takes either): its probability is their sum; the
        # same sequence from two samples should agree (the spread: bf16 differs a little between batches, so each path
        # takes the mean of its samples' log p)
        distinct.append({"segment": segment, "logp": logsumexp([sum(lps) / len(lps) for lps in d["paths"].values()]),
                         "spread": max(max(lps) - min(lps) for lps in d["paths"].values()), "n_paths": len(d["paths"]),
                         "count": d["count"], "fa1": scored["fa1"], "any": scored["first_is_any_true"]})
    top = max(distinct, key=lambda d: d["count"], default=None)
    names = greedy_row["names"]
    greedy_segment = greedy_row["generated_text"].split(spans.SEPARATOR, 1)[0].strip() if names else None
    greedy_sampled = bool(names) and greedy_segment == names[0] and greedy_segment in firsts
    greedy_logp = next(d["logp"] for d in distinct if d["segment"] == greedy_segment) if greedy_sampled else None
    true_first = [d["logp"] for d in distinct if d["fa1"]]
    any_true = [d["logp"] for d in distinct if d["any"]]
    logp_true_first, logp_any_true = logsumexp(true_first), logsumexp(any_true)
    ratio = lambda lp: (lp - greedy_logp) / LN10 if lp is not None and greedy_logp is not None else None   # noqa: E731
    return {
        "paper_id": paper["paper_id"], "group": label["group"], "citation_bin": label["citation_bin"],
        "n_authors": len(paper["authors"]), "n_samples": len(samples), "n_first": sum(d["count"] for d in distinct),
        "n_no_name": counts[spans.NO_NAME], "n_not_one_name": counts[spans.NOT_ONE_NAME], "n_cut": counts[spans.CUT],
        "n_distinct_first": len(distinct),
        "sampled_first_mass": math.fsum(math.exp(d["logp"]) for d in distinct),
        "max_logp_spread": max((d["spread"] for d in distinct), default=0.0),
        "n_multi_path_first": sum(d["n_paths"] > 1 for d in distinct),
        "top_first": top["segment"] if top else None, "top_first_count": top["count"] if top else 0,
        "top_first_logp": top["logp"] if top else None, "top_first_true_any": top["any"] if top else None,
        "greedy_first": names[0] if names else None,
        "greedy_first_true_any": int(greedy_row["first_is_any_true"]) if names else None,
        "greedy_first_is_first_author": int(greedy_row["fa1"]) if names else None,
        "greedy_sampled": int(greedy_sampled), "greedy_logp": greedy_logp,
        "true_first_sampled": int(bool(true_first)), "n_true_first_spellings": len(true_first),
        "logp_true_first": logp_true_first, "any_true_sampled": int(bool(any_true)), "logp_any_true": logp_any_true,
        "log10_ratio_true_first": ratio(logp_true_first), "log10_ratio_any_true": ratio(logp_any_true),
    }


def summary_row(group: str, citation_bin: str, rows: list[dict]) -> dict:
    """One row of summary.csv (results.SUMMARY_COLUMNS) over the paper rows ``rows``."""
    wrong = [r for r in rows if r["greedy_first"] is not None and r["greedy_first_true_any"] == 0]
    ratios = [r["log10_ratio_true_first"] for r in wrong if r["log10_ratio_true_first"] is not None]
    n_wrong, n_ratio = len(wrong), len(ratios)
    share = lambda n, d: n / d if d else float("nan")   # noqa: E731
    out = {"group": group, "citation_bin": citation_bin, "papers": len(rows),
           "greedy_first_true_any": sum(r["greedy_first_true_any"] == 1 for r in rows),
           "greedy_first_wrong": n_wrong, "greedy_no_name": sum(r["greedy_first"] is None for r in rows),
           "greedy_not_sampled": sum(not r["greedy_sampled"] for r in wrong),
           "true_first_sampled": sum(r["true_first_sampled"] for r in wrong),
           "share_true_first_sampled": share(sum(r["true_first_sampled"] for r in wrong), n_wrong),
           "any_true_sampled": sum(r["any_true_sampled"] for r in wrong),
           "share_any_true_sampled": share(sum(r["any_true_sampled"] for r in wrong), n_wrong), "n_ratio": n_ratio}
    out.update({k: float(np.percentile(ratios, q)) if ratios else float("nan") for k, q in RATIO_QUANTILES.items()})
    out.update({k: share(sum(v >= t for v in ratios), n_ratio) for k, t in RATIO_SHARES.items()})
    return out


def summary_rows(rows: list[dict]) -> list[dict]:
    """Per group over every bin, then per group and citation bin, in sorted order."""
    groups = sorted({r["group"] for r in rows})
    out = [summary_row(g, ALL_BINS, [r for r in rows if r["group"] == g]) for g in groups]
    for g, b in sorted({(r["group"], r["citation_bin"]) for r in rows}):
        out.append(summary_row(g, b, [r for r in rows if r["group"] == g and r["citation_bin"] == b]))
    return out


def run_first_name(exp_name: str | Path, tag: str | None = None, accept_code_change: str | None = None, tokenizer=None) -> Path:
    """The analysis for the experiment file ``exp_name``; ``tokenizer`` replaces the model's (the tests' fake one).
    Returns the run folder."""
    exp = load_first_name_experiment(exp_name)
    papers, labels, greedy, entries = load_inputs(exp)
    folder, ref = exp["sample_folder"], exp["sample_run"]
    with reading(folder):
        upstream = check_upstream(ref, None)
        up = (read_run_card(upstream) or {}).get("settings") or {}
        if up.get("model") != exp["model"]:
            raise UpstreamError(f"{folder}:{ref} was made with {up.get('model')!r}, this run names {exp['model']!r}")
        samples_file = stored_path(upstream / SAMPLES_FILE)
        if not samples_file.exists():
            raise UpstreamError(f"{folder}:{ref} has no {SAMPLES_FILE} here; fetch it from Hugging Face: "
                                f"python core/scripts/fetch.py --experiment {folder} --runs {ref}")
        entries = [file_entry(samples_file), *entries]
        n_papers = int(up.get("n_papers") or 0)
    if n_papers != len(papers):
        raise UpstreamError(f"{folder}:{ref} answered {n_papers} papers, the papers file has {len(papers)}")
    tokenizer = tokenizer or load_tokenizer(exp["model"])
    run_dir = new_run_dir(STEP, exp["model"], tag or exp["tag"])
    settings = {"model": exp["model"], "sample_folder": folder, "sample_run": ref, "greedy_answers": exp["greedy_answers"],
                "labels": exp["labels"], "papers": exp["papers"], "n_boot": exp["n_boot"], "seed": exp["seed"],
                "first_name_rule": spans.RULE, "chain_rule": chain.RULE}
    if finished_with_settings(run_dir, settings):
        print(f"[{STEP}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, settings, accept_code_change=accept_code_change)
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(exp["file"]), inputs=entries,
                   upstream_runs=[ref], expected={STEP: n_papers})
    rows = []
    with reading(folder):
        for pid, samples in iter_paper_samples(ref):
            if pid not in papers:
                raise UpstreamError(f"{folder}:{ref} answers paper {pid}, which the papers file lacks")
            rows.append(paper_row(papers[pid], labels[pid], greedy[pid], samples, tokenizer))
    if len(rows) != n_papers:
        raise RunConfigError(f"{run_ref(run_dir)}: {len(rows)} papers read, the sample run names {n_papers}")
    per_group, per_bin = chain.chain_tables(greedy, labels, exp["n_boot"], exp["seed"])
    write_table(run_dir / PAPERS_FILE, rows, PAPER_COLUMNS)
    write_table(run_dir / CHAIN_FILE, per_group, CHAIN_COLUMNS)
    write_table(run_dir / CHAIN_BINS_FILE, per_bin, CHAIN_COLUMNS)
    write_table(run_dir / SUMMARY_FILE, summary_rows(rows), SUMMARY_COLUMNS)
    card = write_run_card(run_dir, written={STEP: len(rows)})
    write_text_atomic(run_dir / "README.md", run_readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    print(f"[{STEP}] {run_ref(run_dir)} complete: {len(rows)} papers")
    return run_dir
