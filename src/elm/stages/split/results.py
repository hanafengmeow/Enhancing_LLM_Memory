"""What a split leaves for the later stages: data/splits/<name>/split.csv (+ card.json) and the papers of
some parts and groups (``papers_of``, the one selection every later stage uses). Two formats: a split from a
filter run (v1: paper_id, bin, split) and a split from a label run (paper_id, citation_bin, group, block_id,
part)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ...authorship.papers import load_candidate_papers
from ...common.config import ConfigError, splits_dir
from ...common.files import spaced_indexes
from ...common.runs import UpstreamError
from ...common.upstream import check_upstream
from ..label.results import new_group_keys, new_group_name, with_new_group_names

SPLIT_FILE = "split.csv"
CARD_FILE = "card.json"
COLUMNS = ("paper_id", "bin", "split")                                      # a split from a filter run (v1)
PART_COLUMNS = ("paper_id", "citation_bin", "group", "block_id", "part")   # a split from a label run

# The parts (the values of the column "part", or "split" in v1), in the order the quotas and the cards use.
PARTS = ("build", "tune", "test")    # vectors / layer and strength / report
BUILD, TUNE, TEST = PARTS
ALREADY_RIGHT = "already_right"      # v1 only: knows_and_says papers; steering must not break them
V1_UNKNOWN = "unknown"               # v1 only: a sample of does_not_know papers (the old-style vector); a part, not the group
EXTRA = (ALREADY_RIGHT, V1_UNKNOWN)
ALL_BINS = "all"                    # the ``bins`` value of papers_of (and of an experiment's papers.bins) that keeps every bin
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
    only some groups (e.g. ["known"]). A split made before 2026-10-18 stores the old group names (``target``
    ...): they come back as today's (label/results.OLD_GROUP_NAMES); the file is never edited."""
    df = with_new_group_names(pd.read_csv(split_file(name), dtype={"paper_id": str}), value_columns=("group",))
    if splits is not None:
        df = df[df[part_column(df)].isin(list(splits))]
    if groups is not None and "group" in df.columns:
        df = df[df["group"].isin(list(new_group_keys(list(groups))))]
    return df


def papers_of(split_df: pd.DataFrame, parts, groups, limit: int | None = None,
              papers: list[dict] | None = None, bins=None, only=None) -> list[dict]:
    """The papers of some parts and groups of a split from a label run, as candidate-paper dicts with ``part``
    and ``group`` added, in the order of papers_9108.csv: the one way every later stage selects papers (plan_v3_code
    section 12 #6). ``groups``: group names, or ``{group: limit}`` (that many papers per group and part, evenly
    spaced through the group's papers in split order; None = all; an old name such as ``target`` is read as today's,
    and so are the group values of ``split_df``); ``limit`` (a smoke test) caps every group too;
    a group whose limit is 0 is left out. ``bins``: None or "all" = every citation bin, else only the papers of
    these bins (the caller checks them against prepare.bins); ``only``: None, or the paper ids allowed (a set:
    e.g. the known papers under the label run's tightened rule); both are applied before the limits, so a limit
    still spaces its papers through the ones kept. ``papers``: the candidate papers (loaded when not given).
    Example: the known build papers of a vectors run are ``papers_of(df, [BUILD], ["known"])``, those of the two lowest
    bins ``papers_of(df, [BUILD], ["known"], bins=["0-2", "3-4"])``, 10 known and 5 unknown tune papers of a
    smoke test ``papers_of(df, [TUNE], {"known": 10, "unknown": 5})``."""
    if "part" not in split_df.columns or "group" not in split_df.columns:
        raise UpstreamError("the split has no part and group columns: it is not a split from a label run (v2 or later)")
    split_df = with_new_group_names(split_df, value_columns=("group",))
    limits = new_group_keys(dict(groups)) if isinstance(groups, dict) else {new_group_name(g): None for g in groups}
    rows = split_df[split_df["part"].isin(list(parts)) & split_df["group"].isin(list(limits))]
    if bins is not None and not (isinstance(bins, str) and bins.lower() == ALL_BINS):
        rows = rows[rows[bin_column(rows)].isin(list(bins))]
    if only is not None:
        rows = rows[rows["paper_id"].isin(set(only))]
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


def require_split(name: str | None, model: str | None = None, smoke: bool = False) -> tuple[pd.DataFrame, dict]:
    """The split and its card, after checking that both exist and (with ``model``, a models.yaml key)
    that the split's source run (a filter run for v1, the label run otherwise) is complete and made
    with the same model (``check_upstream``). Splits are made only by scripts/split/make.py; a
    missing split stops the run, and so does none named (ConfigError: no stage has a default split)."""
    if not name:
        raise ConfigError("no split named: give split: in the experiment file or --split-tag NAME (a folder of data/splits/, "
                          "e.g. v3); there is no default split")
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
