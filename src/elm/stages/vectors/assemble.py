"""The CPU part of a vectors run: from the stored differences, states and typical norm to the finished run
(steps 3 and 5 of pipeline.py's list). No model is needed here, so it is the tail of the GPU job, the whole
work of a re-run whose tensors are complete, and a CPU job of its own when the GPU job stopped before the checks
(scripts/vectors/build.py --no-checks, then --checks-only; scripts/cluster/submit.sh --checks-job): the checks
take about 1 s per layer and split-half repeat on 2,840 papers (the pca singular vectors), 20 minutes and more
in all, during which a GPU job's card would sit idle (Research Computing cancels idle GPU jobs, 2026-10-15).

  vectors   the aggregations and the shuffled controls -> vectors_*.pt and manifest.csv (aggregation.py). A run
            whose files are all there, built from the same papers, keeps them (``stored_vectors``): the GPU job's
            vectors are the run's; a killed run with some of them rebuilds all
  checks    checks.csv, one layer at a time (checks.py)
  report    run.json (status complete) and README.md (report.finish); the log line names the peak memory of the
            process (provenance.peak_memory_gb), the figure the job's --mem must cover
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from ...common.provenance import peak_memory_gb
from .aggregation import aggregate, mean_vector, shuffled_vectors
from .checks import run_checks
from .diffs import DIFF, NEG, POS
from .report import finish, write_manifest, write_table
from .results import (CHECKS_FILE, MANIFEST_FILE, REAL, SHUFFLED, SHUFFLED_AGGREGATION, load_manifest,
                      load_vectors, manifest_rows, save_vector, vector_files)

WMEAN_INFO_KEYS = ("tau", "n_eff", "n_missing")   # what finish reports about the wmean vector (aggregation.aggregate)


def stored_vectors(run_dir: str | Path, method: str, aggregations, seeds, n_papers: int):
    """``(vectors, manifest, wmean_info)`` when the run already holds every vector file it is to write (one per
    aggregation, one per shuffled seed: ``results.vector_files``) and manifest.csv, all of ``method`` and built
    from ``n_papers`` papers; None otherwise (a run killed while writing them, or resumed with more differences
    since, rebuilds them all)."""
    expected = vector_files(run_dir, aggregations, seeds)
    if not (Path(run_dir) / MANIFEST_FILE).exists() or any(not f.exists() for f in expected):
        return None
    vectors = load_vectors(run_dir)
    if ({v["file"] for v in vectors} != {f.name for f in expected}
            or any(v.get("method") != method or int(v.get("n_papers", -1)) != int(n_papers) for v in vectors)):
        return None
    wmean = next((v for v in vectors if v["kind"] == REAL and v["aggregation"] == "wmean"), None)
    info = {k: wmean[k] for k in WMEAN_INFO_KEYS if k in wmean} if wmean else None
    return vectors, load_manifest(run_dir), info


def build_vectors(run_dir: str | Path, diffs: dict, method: str, margins: list[float], vcfg: dict, groups, group_column: str,
                  paper_bins) -> tuple[list[dict], pd.DataFrame, dict | None]:
    """The aggregations (``vcfg["aggregations"]``, the wmean rule from ``vcfg``) and ``vcfg["n_shuffled"]``
    shuffled controls of the differences ``diffs`` (diffs.collect's dict) -> the vector files and manifest.csv;
    returns ``(the stored vectors, the manifest, the wmean info)``."""
    rows, wmean_info, n_papers = [], None, len(diffs["paper_ids"])
    wmean_rule = {"taus": list(vcfg["wmean_taus"]), "min_share": float(vcfg["wmean_min_share"])}
    aggs = aggregate(diffs[DIFF], which=vcfg["aggregations"], margins=margins, **wmean_rule)
    for agg, a in aggs.items():
        meta = {k: v for k, v in a.items() if k not in ("vector", "natural_norm")}
        if agg == "wmean":
            wmean_info = meta
        f = save_vector(run_dir, a["vector"], a["natural_norm"], method, REAL, agg, 0, n_papers, **meta)
        rows += manifest_rows(f.name, method, REAL, agg, 0, n_papers, a["natural_norm"], groups, group_column, paper_bins)
    seeds = range(1, int(vcfg["n_shuffled"]) + 1)
    for seed, s in shuffled_vectors(diffs[DIFF], seeds, mean_vector(diffs[DIFF])).items():
        f = save_vector(run_dir, s["vector"], s["natural_norm"], method, SHUFFLED, SHUFFLED_AGGREGATION, seed, n_papers,
                        signs=s["signs"].tolist())
        rows += manifest_rows(f.name, method, SHUFFLED, SHUFFLED_AGGREGATION, seed, n_papers, s["natural_norm"], groups,
                              group_column, paper_bins)
    return load_vectors(run_dir), write_manifest(run_dir, rows), wmean_info


def vectors_of(run_dir: str | Path, diffs: dict, method: str, margins: list[float], vcfg: dict, groups, group_column: str,
               paper_bins) -> tuple[list[dict], pd.DataFrame, dict | None]:
    """The run's vectors: the stored ones when complete (``stored_vectors``), else built now (``build_vectors``)."""
    seeds = range(1, int(vcfg["n_shuffled"]) + 1)
    stored = stored_vectors(run_dir, method, vcfg["aggregations"], seeds, len(diffs["paper_ids"]))
    if stored is not None:
        print(f"[vectors] the {len(stored[0])} vector files and manifest.csv of this run are kept (built from the same "
              f"{len(diffs['paper_ids'])} papers)")
        return stored
    return build_vectors(run_dir, diffs, method, margins, vcfg, groups, group_column, paper_bins)


def assemble(run_dir: str | Path, method: str, diffs: dict, states: dict | None, typical: pd.DataFrame, vectors: list[dict],
             manifest: pd.DataFrame, wmean_info: dict | None, margins: list[float], strong: list[bool], vcfg: dict,
             seed: int, bins: list[str], bin_of: dict[str, str], others: list, summary: dict) -> Path:
    """checks.csv from the differences, the states and the vectors (no checks when ``states`` is None: a run with
    ``checks: false``), then the run card and README.md (``summary``: the counts report.finish takes that the pipeline
    gathers before any model: the build papers, the false lists, the leakage); the log line names the time and the
    peak memory of the process."""
    if states is None:
        finish(run_dir, method, manifest, typical, None, n_tune=0, n_skipped=len(diffs["skipped"]),
               n_fallback=int(diffs["n_fallback"]), wmean_info=wmean_info, n_papers=len(diffs["paper_ids"]),
               checks_run=False, **summary)
        print(f"done (no checks: vectors.checks false) -> {run_dir}\nvectors: {sorted(manifest['file'].unique())}")
        return Path(run_dir)
    t0 = time.time()
    state_data = {"paper_ids": states["paper_ids"], "groups": states["groups"], POS: states[POS], NEG: states[NEG]}
    checks = run_checks(method, diffs[DIFF], margins, strong, state_data, vectors, int(vcfg["split_half_repeats"]), int(seed),
                        aggregations=list(vcfg["aggregations"]), others=others,
                        bins=[bin_of.get(pid) for pid in diffs["paper_ids"]],
                        top_bins=bins[max(0, len(bins) - int(vcfg["n_top_bins"])):],
                        taus=list(vcfg["wmean_taus"]), min_share=float(vcfg["wmean_min_share"]))
    write_table(run_dir, CHECKS_FILE, checks)
    print(f"[vectors] checks of {len(diffs['paper_ids'])} papers x {diffs[DIFF].shape[1]} layers in {time.time() - t0:.0f} s; "
          f"peak memory of this process {peak_memory_gb():.1f} GB")
    finish(run_dir, method, manifest, typical, checks, n_tune=len(states["paper_ids"]), n_skipped=len(diffs["skipped"]),
           n_fallback=int(diffs["n_fallback"]) + int(states["n_fallback"]), wmean_info=wmean_info,
           n_papers=len(diffs["paper_ids"]), **summary)
    print(f"done -> {run_dir}\nvectors: {sorted(manifest['file'].unique())}")
    return Path(run_dir)

