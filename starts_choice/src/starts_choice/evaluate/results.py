"""What an evaluate run writes and how it is read back: the names, the tables with every column and its meaning, the
writer, the loaders and the run's README.

    data/runs/evaluate/<date>_<model>_<tag>/papers.csv       one row per paper, pool and selector (PAPER_COLUMNS)
    data/runs/evaluate/<date>_<model>_<tag>/pools.csv        one row per paper and pool (POOL_COLUMNS)
    data/runs/evaluate/<date>_<model>_<tag>/summary.csv      per group, band, pool and selector (SUMMARY_COLUMNS)
    data/runs/evaluate/<date>_<model>_<tag>/direct.csv       starts minus ordinary, paired (DIRECT_COLUMNS)
    data/runs/evaluate/<date>_<model>_<tag>/coverage.csv     per group, band and pool (COVERAGE_COLUMNS)
    data/runs/evaluate/<date>_<model>_<tag>/donor_null.csv   per group, band and pool (DONOR_COLUMNS)
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import pandas as pd
from shared_core.common.runs import COMPLETE, UpstreamError, read_run_card, resolve_run, run_ref

STEP = "evaluate"
CHOICE = "choice"                                     # the selector that reads a choice question
SELECTORS = ("count", "forward_sum", "forward_mean", CHOICE)     # what picks the returned answer from a pool
ALL = "all"                                           # the row over every group, or over every citation band
GROUPS = ("known", "notsure", "recalled", "unknown")  # the paper groups of the split (label run of split v3)
BANDS = {"<=32": ("0-2", "3-4", "5-8", "9-16", "17-32"), "33-512": ("33-64", "65-128", "129-256", "257-512"),
         ">512": ("513-1024", "1025-2048", "2049-4096", "4097+")}       # citation band -> the dataset's citation bins
METRICS = ("m", "m_strict", "h", "names", "recall", "jaccard")
METRIC_MEANING = {"m": "true authors named (M: identities matched at levels L1-L4)",
                  "m_strict": "true authors named at match levels L1-L3 (strict M: surname + first initial alone, L4, is not enough)",
                  "h": "made-up names (H: names written that match no true author)", "names": "names written",
                  "recall": "M / (M + U), U = true authors not named: the share of the true authors named",
                  "jaccard": "M / (M + U + H) = 1 - HR2: fewer made-up names raise it with M fixed, so it is not recall"}
PAPERS_FILE, POOLS_FILE, SUMMARY_FILE = "papers.csv", "pools.csv", "summary.csv"
DIRECT_FILE, COVERAGE_FILE, DONOR_FILE = "direct.csv", "coverage.csv", "donor_null.csv"
PRIMARY_KEYS = ("group", "band", "arm", "k", "selector")     # what names the primary row of summary.csv

_PAPER = {"paper_id": "the paper", "group": "its group in the split (known, notsure, recalled, unknown)",
          "citation_bin": "its citation bin (the dataset's)", "band": "its citation band: <=32, 33-512 or >512 citations (BANDS)",
          "block_id": "its author block in the split (the unit the intervals resample)",
          "arm": "the pool: starts (forced answer starts, the method) or ordinary (stored samples at T = 0.7, the comparator)",
          "k": "the pool's size: its first k candidates"}
_STRATUM = {"group": "the papers' group, or all", "band": "the papers' citation band, or all",
            "arm": _PAPER["arm"], "k": _PAPER["k"]}
PAPER_COLUMNS = {
    **_PAPER,
    "selector": "what picks the returned answer from the pool: count, forward_sum, forward_mean or choice (the model's own choice)",
    "answer": "the returned answer's place among the pool's distinct answers (answers.jsonl of the answer run); empty when the pool holds no answer with a name",
    **{f"ref_{x}": f"the reference (the stored greedy answer): {v}" for x, v in METRIC_MEANING.items()},
    **{x: f"the returned answer: {v}" for x, v in METRIC_MEANING.items()},
    **{f"d_{x}": f"returned minus reference, {x}" for x in METRICS},
    "recovered_ids": "true authors the returned answer names and the reference does not",
    "lost_ids": "true authors the reference names and the returned answer does not",
    "recovered_names": "those recovered true authors, joined with '; '",
    "lost_names": "those lost true authors, joined with '; '",
    "rescued": "1 when the reference names no true author and the returned answer names one (M 0 -> above 0)",
    "lost": "1 when the reference names a true author and the returned answer names none",
}
POOL_COLUMNS = {
    **_PAPER,
    "pool_true": "true authors named by any candidate of the pool",
    "pool_strict": "the same at match levels L1-L3",
    "covered": "1 when some candidate of the pool names a true author",
    "covered_strict": "the same at match levels L1-L3",
    "tokens": "tokens the pool took: every candidate's prompt and generated tokens plus the pool's shared pass (ordinary: the stored samples' tokens, a proxy, not compute of this run)",
    "distinct": "distinct answers in the pool (by their shown names)",
    "donors": "donor papers drawn for the paper: up to n_donors other papers of its field and citation bin from another author block",
    "donor_true": "the mean, over the donors, of the donor's true authors the pool names (empty without a donor)",
    "donor_any": "the share of the donors with a true author the pool names (empty without a donor)",
}
SUMMARY_COLUMNS = {
    **_STRATUM, "selector": PAPER_COLUMNS["selector"], "papers": "papers in the row",
    **{k: v for x in METRICS for k, v in {
        f"ref_{x}": f"mean over the papers of the reference's {x}", x: f"mean over the papers of the returned answer's {x}",
        f"d_{x}": f"mean paired difference, returned minus reference, {x}",
        f"d_{x}_low": f"lower end of the 95% interval of d_{x} (percentile bootstrap over author blocks)",
        f"d_{x}_high": "upper end of that interval"}.items()},
    "ref_m_total": "true authors named by the reference, summed over the papers",
    "m_total": "true authors named by the returned answers, summed over the papers",
    "recovered_ids": "true authors recovered, summed over the papers",
    "lost_ids": "true authors lost, summed over the papers",
    "rescued": "papers rescued (reference M 0, returned M above 0)",
    "lost": "papers lost (reference M above 0, returned M 0)",
}
DIRECT_COLUMNS = {
    "group": _STRATUM["group"], "band": _STRATUM["band"], "k": "the size of both pools", "selector": PAPER_COLUMNS["selector"],
    "papers": "papers in the row (each has both pools)",
    **{k: v for x in METRICS for k, v in {
        f"ordinary_{x}": f"mean over the papers of the ordinary pool's returned answer's {x}",
        f"starts_{x}": f"mean over the papers of the starts pool's returned answer's {x}",
        f"d_{x}": f"mean paired difference, starts minus ordinary, {x}",
        f"d_{x}_low": f"lower end of the 95% interval of d_{x} (percentile bootstrap over author blocks)",
        f"d_{x}_high": "upper end of that interval"}.items()},
}
COVERAGE_COLUMNS = {
    **_STRATUM, "papers": "papers (questions) in the row",
    "covered": "questions with a true author somewhere in the pool", "covered_share": "covered / papers",
    "covered_strict": "the same at match levels L1-L3",
    "pool_true": "true identities in the pools, summed over the papers", "pool_strict": "the same at match levels L1-L3",
    "tokens": "tokens per question (mean of pools.csv tokens)", "distinct": "distinct answers per question (mean)",
    "ref_covered": "questions whose stored greedy answer names a true author",
    "ref_m_total": "true authors named by the stored greedy answers, summed",
    "d_covered": "starts rows only: covered share of the starts pool minus that of the ordinary pool of the same size, paired",
    "d_covered_low": "lower end of its 95% interval (percentile bootstrap over author blocks)",
    "d_covered_high": "upper end of that interval",
}
DONOR_COLUMNS = {
    **_STRATUM, "papers": "papers in the row", "papers_with_donors": "papers with at least one donor",
    "donors": "donors per paper (mean)",
    "donor_true": "mean over the papers with donors of pools.csv donor_true: other papers' true authors the pool names by chance",
    "donor_any": "mean over the papers with donors of pools.csv donor_any",
    "own_true": "mean over the papers of pools.csv pool_true: the paper's own true authors the pool names",
    "covered_share": "share of the papers whose pool names an own true author",
}
TABLES = {PAPERS_FILE: PAPER_COLUMNS, POOLS_FILE: POOL_COLUMNS, SUMMARY_FILE: SUMMARY_COLUMNS, DIRECT_FILE: DIRECT_COLUMNS,
          COVERAGE_FILE: COVERAGE_COLUMNS, DONOR_FILE: DONOR_COLUMNS}


def write_table(run_dir: Path, name: str, rows: list[dict]) -> None:
    """Write a table of TABLES with its columns in their documented order; a row with a column the table does not
    document, or without one it does, is refused, and so is an empty table. A missing value (None, NaN) is written
    empty."""
    columns = list(TABLES[name])
    if not rows:
        raise ValueError(f"{name}: no rows")
    for r in rows:
        if set(r) != set(columns):
            raise ValueError(f"{name}: a row has the columns {sorted(set(r) ^ set(columns))} too many or too few")
    blank = lambda v: "" if v is None or (isinstance(v, float) and math.isnan(v)) else v      # noqa: E731
    with open(run_dir / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows({k: blank(v) for k, v in r.items()} for r in rows)


def complete_run_dir(ref: str | Path) -> Path:
    """The folder of a complete evaluate run; UpstreamError for a run of another step, a missing or incomplete run."""
    d = resolve_run(ref)
    if not run_ref(d).startswith(f"{STEP}/"):
        raise UpstreamError(f"{ref}: not a run of the {STEP} step (its runs are {STEP}/<run id>)")
    card = read_run_card(d)
    if not card or card.get("status") != COMPLETE:
        raise UpstreamError(f"{ref}: no complete {STEP} run there (run.json status {card.get('status') if card else None!r})")
    return d


def load_table(ref: str | Path, name: str) -> pd.DataFrame:
    """A table of a complete evaluate run (``name``: a file of TABLES), ids and labels as text."""
    if name not in TABLES:
        raise UpstreamError(f"{name} is not a table of the {STEP} step ({', '.join(TABLES)})")
    return pd.read_csv(complete_run_dir(ref) / name, dtype={"paper_id": str, "group": str, "band": str, "citation_bin": str,
                                                            "arm": str, "selector": str})


def load_primary(ref: str | Path) -> dict:
    """The primary row of a complete evaluate run, as its run.json records it (``primary``)."""
    return read_run_card(complete_run_dir(ref))["primary"]


def run_readme(card: dict) -> str:
    """A run's README.md: what it is, its upstream runs and settings, the primary row, every table with every column."""
    s, p = card.get("settings") or {}, card.get("primary") or {}
    tables = []
    for name, columns in TABLES.items():
        tables += [f"`{name}`:", "", "| Column | Meaning |", "|---|---|", *(f"| {k} | {v} |" for k, v in columns.items()), ""]
    return "\n".join([
        f"# {card.get('run_id')}", "",
        "starts_choice, the evaluate step (starts_choice/docs/designdoc.md): the answer each selector returns from each "
        "pool of the answer runs, scored against the true authors and compared with the stored greedy answer; paired "
        "differences with 95% percentile bootstrap intervals over author blocks, per group and citation band.", "",
        f"- status: {card.get('status')}; part: {s.get('part')}; papers: {s.get('n_papers')}",
        "- answer runs: " + ", ".join(card.get("upstream_runs") or []),
        f"- bootstrap: {s.get('n_bootstrap')} resamples, level {s.get('ci_level')}, seed {s.get('seed')}; donors per paper: "
        f"up to {s.get('n_donors')}",
        f"- primary row ({', '.join(f'{k} {p.get(k)}' for k in PRIMARY_KEYS)}): M per paper, reference {p.get('ref_m')} -> "
        f"returned {p.get('m')}, difference {p.get('d_m')} [{p.get('d_m_low')}, {p.get('d_m_high')}] on {p.get('papers')} papers",
        "- inputs: " + ", ".join(f"{e['file']} ({e['sha256'][:8]})" for e in card.get("inputs", [])),
        f"- experiment file: {(card.get('experiment') or {}).get('file')}; code commit: {card.get('git_commit')}", "",
        "## Tables", "", *tables,
    ])
