"""What a split leaves for the later stages: data/splits/<name>/split.csv (+ card.json), and the papers
of each split group with the model's filter-stage answers."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ...authorship.papers import load_candidate_papers
from ...common.config import splits_dir
from ...common.runs import UpstreamError, check_upstream
from ..filter.results import load_open_answers

SPLIT_FILE = "split.csv"
CARD_FILE = "card.json"
COLUMNS = ("paper_id", "bin", "split")

# The split groups (the values of the column "split").
SPLITS = ("build", "tune", "test")   # knows_but_cant_say papers: vectors / layer and strength / report
BUILD, TUNE, TEST = SPLITS
ALREADY_RIGHT = "already_right"      # knows_and_says papers: steering must not break them
UNKNOWN = "unknown"                  # a sample of does_not_know papers (only for the old-style vector)
EXTRA = (ALREADY_RIGHT, UNKNOWN)
# Every column this stage writes, per file (checked against README.md by tests/test_architecture.py).
WRITTEN_COLUMNS = {SPLIT_FILE: COLUMNS}


def split_dir(name: str) -> Path:
    """data/splits/<name>/"""
    return splits_dir() / name


def split_file(name: str) -> Path:
    """data/splits/<name>/split.csv"""
    return split_dir(name) / SPLIT_FILE


def load_split(name: str, splits=None) -> pd.DataFrame:
    """The split file, optionally only some split groups (e.g. ["build"])."""
    df = pd.read_csv(split_file(name), dtype={"paper_id": str})
    return df if splits is None else df[df["split"].isin(list(splits))]


def load_card(name: str) -> dict | None:
    """card.json of a split (how it was made), or None."""
    f = split_dir(name) / CARD_FILE
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def require_split(name: str, model: str | None = None, smoke: bool = False) -> tuple[pd.DataFrame, dict]:
    """The split and its card, after checking that both exist and (with ``model``, a models.yaml key)
    that the split's source run is complete and made with the same model (``check_upstream``).
    Splits are made only by scripts/split/make.py; a missing split stops the run."""
    card = load_card(name)
    if not split_file(name).exists() or card is None:
        msg = f"split {name!r} does not exist ({split_dir(name)}): make it with scripts/split/make.py --name {name}"
        print(f"WARNING: {msg}. Stopping.")
        raise UpstreamError(msg)
    if model:
        check_upstream(card["source_run"], model, smoke=smoke)
    return load_split(name), card


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Papers per bin and split group (what the split file contains)."""
    return df.pivot_table(index="bin", columns="split", values="paper_id", aggfunc="count", fill_value=0)


def papers_for(split_df: pd.DataFrame, source_run: str | Path) -> tuple[list[dict], dict[str, str]]:
    """The papers of a split table as dicts (paper_id, title, year, field, citation_bin, authors,
    split) plus ``{paper_id: generated_text}`` of the filter run ``source_run`` (usually the split's source run)."""
    want = dict(zip(split_df["paper_id"], split_df["split"]))
    papers = [{**p, "split": want[p["paper_id"]]} for p in load_candidate_papers() if p["paper_id"] in want]
    return papers, load_open_answers(source_run, paper_ids=want)


def limit_per_split(papers: list[dict], limit: int | None) -> list[dict]:
    """At most ``limit`` papers per split group (keeps every group represented; smoke tests)."""
    if not limit:
        return papers
    out, seen = [], {}
    for p in papers:
        s = p.get("split", "")
        if seen.get(s, 0) < limit:
            out.append(p)
            seen[s] = seen.get(s, 0) + 1
    return out
