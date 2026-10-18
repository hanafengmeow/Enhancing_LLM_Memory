"""Which build papers a vectors run builds from: the experiment's ``papers`` section (PAPERS_KEYS), checked
before any model is loaded. Three choices, each recorded in run.json and manifest.csv:

  groups        the split groups whose build papers are used (default: known only); the paper combinations of
                docs/experiment_design.md step 4: [known], [known, notsure], [known, notsure, recalled]
  group_column  group (the split's own groups, the default) or group_tight: only the known papers that are known
                under the label run's tightened rule too (a subset; the pilot's sources b and c); only with groups
                [known], since the tightened rule moves papers between known and notsure
  bins          all, or a list of citation bins of prepare.bins (the pilot's sources c_low / c_mid / c_high)

Example: ``{'groups': ['known', 'notsure', 'recalled']}`` -> every known, notsure and recalled build paper of the
split, every bin. The pool the false lists are drawn from is the whole build part either way (negatives.py), so the
selection never changes which teams a false list may come from.
"""

from __future__ import annotations

from pathlib import Path

from ...common import runs
from ...common.config import ConfigError, check_keys
from ..label.results import GROUP_COLUMN, GROUP_COLUMNS, GROUPS, KNOWN, NOTSURE, RECALLED, UNKNOWN, load_labels, new_group_name
from ..split.results import ALL_BINS, BUILD, papers_of
from .results import bins_label

PAPERS_KEYS = ("limit", "bins", "group_column", "groups")
DEFAULT_GROUPS = (KNOWN,)          # the build papers of a run whose papers section names no groups (every run before 2026-10-18)
NAMING_ORDER = (KNOWN, NOTSURE, RECALLED, UNKNOWN)   # the order a combination is named in (known+notsure+recalled), as in the design


def build_selection(papers: dict | None, all_bins: list[str]) -> tuple[str, list[str] | None]:
    """The label column (``group_column``: ``group`` = every known build paper of the split, the default;
    ``group_tight`` = those that are known under the tightened rule in the split's label run, ``tight_known``) and the
    citation bins (``bins``: "all" = None, or a list in the order of ``all_bins``, base.yaml prepare.bins; an unknown
    or repeated bin and an empty list are refused, ConfigError) of the experiment's ``papers`` section (PAPERS_KEYS).
    Example: ``{"bins": ["3-4", "0-2"], "group_column": "group_tight"}`` -> ``("group_tight", ["0-2", "3-4"])``."""
    pcfg = check_keys(papers, PAPERS_KEYS, "papers of the vectors experiment")
    group_column = pcfg.get("group_column") or GROUP_COLUMN
    if group_column not in GROUP_COLUMNS:
        raise ConfigError(f"papers.group_column must be one of {GROUP_COLUMNS}, got {group_column!r}")
    bins = pcfg.get("bins", ALL_BINS)
    if bins is None or (isinstance(bins, str) and bins.lower() == ALL_BINS):
        return group_column, None
    if isinstance(bins, str) or not bins:
        raise ConfigError(f"papers.bins must be 'all' or a non-empty list of citation bins, got {bins!r}")
    unknown = [b for b in bins if b not in all_bins]
    if unknown or len(set(bins)) != len(bins):
        raise ConfigError(f"papers.bins holds unknown or repeated bins {unknown or list(bins)}; config/base.yaml prepare.bins "
                          f"are {all_bins}")
    return group_column, [b for b in all_bins if b in bins]


def build_groups(papers: dict | None) -> tuple[str, ...]:
    """The groups of ``papers.groups`` in NAMING_ORDER (an old name such as ``target`` read as
    today's); DEFAULT_GROUPS when it is not given. Refused (ConfigError): an empty, repeated or unknown group, and
    ``group_column: group_tight`` with any group but known (the tightened rule decides only which known papers are
    kept). Example: ``{'groups': ['notsure', 'known']}`` -> ``('known', 'notsure')``."""
    pcfg = check_keys(papers, PAPERS_KEYS, "papers of the vectors experiment")
    given = pcfg.get("groups")
    if given is None:
        return DEFAULT_GROUPS
    if isinstance(given, str) or not given:
        raise ConfigError(f"papers.groups must be a non-empty list of groups of {GROUPS}, got {given!r}")
    names = [new_group_name(g) for g in given]
    if set(names) - set(GROUPS) or len(set(names)) != len(names):
        raise ConfigError(f"papers.groups holds unknown or repeated groups {list(given)}; the groups are {GROUPS}")
    groups = tuple(g for g in NAMING_ORDER if g in names)
    if (pcfg.get("group_column") or GROUP_COLUMN) != GROUP_COLUMN and groups != (KNOWN,):
        raise ConfigError(f"papers.group_column {pcfg['group_column']!r} selects among the known papers only; with "
                          f"papers.groups {list(groups)} it is refused")
    return groups


def tight_known(label_run: str | Path, group_column: str) -> set[str] | None:
    """The paper ids allowed as known build papers under ``group_column``: None for ``group`` (every known build paper
    of the split), else the papers whose value in that column of the label run (the split's own) is ``known``; a label
    run without the column is refused (UpstreamError)."""
    if group_column == GROUP_COLUMN:
        return None
    df = load_labels(label_run)
    if group_column not in df.columns:
        raise runs.UpstreamError(f"label run {runs.run_ref(label_run)} has no column {group_column!r} (its columns: "
                                 f"{list(df.columns)}): papers.group_column must be one of {GROUP_COLUMNS}")
    return set(df.loc[df[group_column] == KNOWN, "paper_id"])


def build_papers(split_df, groups: tuple[str, ...], limit: int | None, papers: list[dict], paper_bins, allowed,
                 group_column: str, split_tag: str) -> list[dict]:
    """The build papers of ``groups`` (in bins ``paper_bins``, among ``allowed`` when the tightened rule applies),
    in the order of papers_9108.csv; refused (UpstreamError) when a group has none, so a run never builds silently
    from fewer groups than it names."""
    build = papers_of(split_df, [BUILD], list(groups), limit, papers, bins=paper_bins, only=allowed)
    empty = [g for g in groups if not any(p["group"] == g for p in build)]
    if empty:
        raise runs.UpstreamError(f"no {' / '.join(empty)} build paper under column {group_column!r} in bins "
                                 f"{bins_label(paper_bins)} of split {split_tag!r}: nothing to build that part of the vector from")
    return build
