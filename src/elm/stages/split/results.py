"""What a split leaves for the later stages: data/splits/<name>/split.csv (+ card.json), and the papers
of each part with the model's filter-stage answers. Two formats: a split from a filter run (v1:
paper_id, bin, split) and a split from a label run (paper_id, citation_bin, group, block_id, part)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ...authorship.papers import load_candidate_papers
from ...common.config import splits_dir
from ...common.files import spaced_indexes
from ...common.runs import UpstreamError
from ...common.upstream import check_upstream
from ..filter.results import load_open_answers

SPLIT_FILE = "split.csv"
CARD_FILE = "card.json"
COLUMNS = ("paper_id", "bin", "split")                                      # a split from a filter run (v1)
PART_COLUMNS = ("paper_id", "citation_bin", "group", "block_id", "part")   # a split from a label run

# The parts (the values of the column "split" or "part").
SPLITS = ("build", "tune", "test")   # vectors / layer and strength / report
BUILD, TUNE, TEST = SPLITS
ALREADY_RIGHT = "already_right"      # v1 only: knows_and_says papers; steering must not break them
UNKNOWN = "unknown"                  # v1 only: a sample of does_not_know papers (the old-style vector)
EXTRA = (ALREADY_RIGHT, UNKNOWN)
# Every column this stage writes, per file (checked against README.md by tests/test_architecture.py).
WRITTEN_COLUMNS = {SPLIT_FILE: (*COLUMNS, *PART_COLUMNS[1:])}


def split_dir(name: str) -> Path:
    """data/splits/<name>/"""
    return splits_dir() / name


def split_file(name: str) -> Path:
    """data/splits/<name>/split.csv"""
    return split_dir(name) / SPLIT_FILE


def part_column(df: pd.DataFrame) -> str:
    """The column that holds the part: ``part`` (from a label run) or ``split`` (v1)."""
    return "part" if "part" in df.columns else "split"


def bin_column(df: pd.DataFrame) -> str:
    return "citation_bin" if "citation_bin" in df.columns else "bin"


def load_split(name: str, splits=None, groups=None) -> pd.DataFrame:
    """The split file, optionally only some parts (e.g. ["build"]) and, for a split from a label run,
    only some groups (e.g. ["target"])."""
    df = pd.read_csv(split_file(name), dtype={"paper_id": str})
    if splits is not None:
        df = df[df[part_column(df)].isin(list(splits))]
    if groups is not None and "group" in df.columns:
        df = df[df["group"].isin(list(groups))]
    return df


def papers_of(split_df: pd.DataFrame, parts, groups, limit: int | None = None,
              papers: list[dict] | None = None) -> list[dict]:
    """The papers of some parts and groups of a split from a label run, as candidate-paper dicts with ``part``
    and ``group`` added, in the order of papers_9108.csv: the one way every later stage selects papers (plan_v3_code
    section 12 #6). ``groups``: group names, or ``{group: limit}`` (that many papers per group and part, evenly
    spaced through the group's papers in split order; None = all); ``limit`` (a smoke test) caps every group too;
    a group whose limit is 0 is left out. ``papers``: the candidate papers (loaded when not given). Example: the
    build targets of a vectors run are ``papers_of(df, [BUILD], ["target"])``, 10 tune targets and 5 tune controls
    of a smoke test ``papers_of(df, [TUNE], {"target": 10, "control": 5})``."""
    if "part" not in split_df.columns or "group" not in split_df.columns:
        raise UpstreamError("the split has no part and group columns: it is not a split from a label run (v2 or later)")
    limits = dict(groups) if isinstance(groups, dict) else {g: None for g in groups}
    rows = split_df[split_df["part"].isin(list(parts)) & split_df["group"].isin(list(limits))]
    chosen: dict[str, dict] = {}
    for (part, group), g in rows.groupby(["part", "group"], sort=False):
        ids = g["paper_id"].tolist()
        n = min(x for x in (limits[group], limit, len(ids)) if x is not None)
        for i in spaced_indexes(len(ids), n) if n > 0 else ():
            chosen[ids[i]] = {"part": part, "group": group}
    return [{**p, **chosen[p["paper_id"]]} for p in (papers or load_candidate_papers()) if p["paper_id"] in chosen]


def load_card(name: str) -> dict | None:
    """card.json of a split (how it was made), or None."""
    f = split_dir(name) / CARD_FILE
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def require_split(name: str, model: str | None = None, smoke: bool = False) -> tuple[pd.DataFrame, dict]:
    """The split and its card, after checking that both exist and (with ``model``, a models.yaml key)
    that the split's source run (a filter run for v1, the label run otherwise) is complete and made
    with the same model (``check_upstream``). Splits are made only by scripts/split/make.py; a
    missing split stops the run."""
    card = load_card(name)
    if not split_file(name).exists() or card is None:
        msg = f"split {name!r} does not exist ({split_dir(name)}): make it with scripts/split/make.py --name {name}"
        print(f"WARNING: {msg}. Stopping.")
        raise UpstreamError(msg)
    if model:
        check_upstream(card["source_run"], model, smoke=smoke)
    return load_split(name), card


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Papers per bin and part (what the split file contains)."""
    return df.pivot_table(index=bin_column(df), columns=part_column(df), values="paper_id", aggfunc="count", fill_value=0)


def papers_for(split_df: pd.DataFrame, source_run: str | Path) -> tuple[list[dict], dict[str, str]]:
    """The papers of a split table as dicts (paper_id, title, year, field, citation_bin, authors,
    split = the part) plus ``{paper_id: generated_text}`` of the filter run ``source_run`` (the
    split's source run for v1; for a split from a label run, the label run's filter run)."""
    want = dict(zip(split_df["paper_id"], split_df[part_column(split_df)]))
    papers = [{**p, "split": want[p["paper_id"]]} for p in load_candidate_papers() if p["paper_id"] in want]
    return papers, load_open_answers(source_run, paper_ids=want)


def limit_per_split(papers: list[dict], limit: int | None) -> list[dict]:
    """At most ``limit`` papers per part (keeps every part represented; smoke tests)."""
    if not limit:
        return papers
    out, seen = [], {}
    for p in papers:
        s = p.get("split", "")
        if seen.get(s, 0) < limit:
            out.append(p)
            seen[s] = seen.get(s, 0) + 1
    return out
