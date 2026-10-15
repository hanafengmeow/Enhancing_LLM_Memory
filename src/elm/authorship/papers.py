"""The papers: the old team's 9,108-paper evaluation sample, the choice of candidate papers, and the
prepared files (papers_9108.csv and one mc_<mode>.jsonl per MC mode, in data/prepared/).

The field pools for the wrong MC options must be built from ALL 9,108 papers,
not only the chosen ones, so the distractor names are drawn from the same pool
as in the paper (see distractors/).
"""

from __future__ import annotations

import csv
import gzip
import json
import random
from pathlib import Path

import pandas as pd

from ..common.config import load_config, path, prepared_dir
from ..common.files import spaced_indexes, write_jsonl

EVAL_SAMPLE_FILE = "eval_sample_9108.csv.gz"
PAPERS_FILE = "papers_9108.csv"

PAPER_COLUMNS = [
    "paper_id", "title", "year", "field", "citations", "citation_bin",
    "n_authors", "authors_json",
]


def bins_in_order(present) -> list[str]:
    """The citation bins of ``present`` (any iterable of bin names; NaN and None are skipped) in the order of
    base.yaml prepare.bins, then any other bin found there, sorted: the one rule every per-bin table follows,
    so an unexpected bin is shown at the end instead of dropped (the old filter table dropped it)."""
    found = {b for b in present if isinstance(b, str)}
    known = [b for b in load_config()["prepare"]["bins"] if b in found]
    return known + sorted(found - set(known))


def mc_file_name(mode: str) -> str:
    """``mc_<mode>.jsonl``: the MC questions of one mode."""
    return f"mc_{mode}.jsonl"


# ── loading ──────────────────────────────────────────────────────────────────

def load_eval_sample(file: Path | None = None) -> list[dict]:
    """All 9,108 papers as dicts (paper_id, title, year, field, citations,
    citation_bin, authors). Titles are whitespace-normalised because 7 of
    them contain stray newlines in the release file."""
    file = file or path("external") / EVAL_SAMPLE_FILE
    papers = []
    with gzip.open(file, "rt", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            papers.append({
                "paper_id": row["paper_id"],
                "title": " ".join(row["title"].split()),
                "year": int(row["year"]),
                "field": row["field"],
                "citations": int(row["citations"]),
                "citation_bin": row["citation_bin"],
                "authors": json.loads(row["authors"]),
            })
    return papers


def load_candidate_papers(limit: int | None = None) -> list[dict]:
    """The candidate papers from data/prepared/papers_9108.csv. With ``limit``,
    only N papers evenly spaced through the list (see ``spaced_indexes``)."""
    df = pd.read_csv(prepared_dir() / PAPERS_FILE, dtype={"paper_id": str})
    df = df.iloc[spaced_indexes(len(df), limit)]
    papers = []
    for row in df.itertuples(index=False):
        papers.append({
            "paper_id": row.paper_id, "title": row.title, "year": int(row.year),
            "field": row.field, "citations": int(row.citations),
            "citation_bin": row.citation_bin, "authors": json.loads(row.authors_json),
        })
    return papers


# ── sampling ─────────────────────────────────────────────────────────────────

def select_candidates(papers: list[dict], bins: list[str], per_bin: int | str | None,
                      seed: int) -> list[dict]:
    """Choose the candidate papers, bin by bin (in the order of ``bins``).

    ``per_bin = "all"`` (or None): every paper of the bin, in file order, no
    randomness. ``per_bin = <number>``: a random sample of that size from each
    bin (seeded).
    """
    take_all = per_bin is None or str(per_bin).strip().lower() == "all"
    if not take_all:
        per_bin = int(per_bin)
    rnd = random.Random(seed)
    chosen = []
    for b in bins:
        pool = [p for p in papers if p["citation_bin"] == b]
        if take_all:
            chosen.extend(pool)
            continue
        if len(pool) < per_bin:
            raise ValueError(f"bin {b!r} has only {len(pool)} papers, need {per_bin}")
        chosen.extend(rnd.sample(pool, per_bin))
    return chosen


# ── writing ──────────────────────────────────────────────────────────────────

def write_candidates(chosen: list[dict], items: dict[str, list[dict]],
                     out_dir: Path | None = None) -> list[Path]:
    """Write papers_9108.csv and one mc_<mode>.jsonl per mode. Returns the paths."""
    out_dir = out_dir or prepared_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []

    papers_path = out_dir / PAPERS_FILE
    with open(papers_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PAPER_COLUMNS)
        w.writeheader()
        for p in chosen:
            w.writerow({
                "paper_id": p["paper_id"], "title": p["title"], "year": p["year"],
                "field": p["field"], "citations": p["citations"],
                "citation_bin": p["citation_bin"], "n_authors": len(p["authors"]),
                "authors_json": json.dumps(p["authors"], ensure_ascii=False),
            })
    written.append(papers_path)

    for mode, records in items.items():
        written.append(write_mc_file(mode, records, out_dir))
    return written


def write_mc_file(mode: str, records: list[dict], out_dir: Path | None = None) -> Path:
    """Write data/prepared/mc_<mode>.jsonl (one MC question per line)."""
    out_dir = out_dir or prepared_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    return write_jsonl(out_dir / mc_file_name(mode), records)
