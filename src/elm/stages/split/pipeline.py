"""Split: choose the papers for steering once, so every later run uses the same papers. Two paths:

* **from a label run** (plan v3; ``--label-run``): the labelled papers of every group that base.yaml
  split.group_fractions lists, the groups read from the column ``--group-column`` names (``group``, or
  ``group_tight`` for the tightened rule), in the bins of base.yaml split.label_bins. Each group is cut per citation
  bin into the parts and shares its fractions give (docs/experiment_design.md step 3: known and notsure
  build / tune / test 50 / 10 / 40 %, recalled 50 / 25 / 25 %, unknown tune / test 50 / 50 %); a group not listed gets
  no part and is not in split.csv. Whole **blocks** (papers whose authors share surname +
  first initial + field, stages/split/blocks.py) go to one part, greedily (stages/split/parts.py). The label run
  is checked first (checks.py): ``checks_passed`` (else refused unless ``allow_failed_checks``), its floor check
  for the chosen column (else refused unless ``allow_failed_floor_check``) and its papers file; the card records
  both flags, the floor check, the papers hash and the known test papers under each group column (with a note under
  base.yaml split.min_test_known, plan 9b).
* **from a filter run** (split v1, kept so v1 rebuilds byte for byte): ``knows_but_cant_say`` papers
  (strict rule, stages/filter/old/groups.py) in the configured bins are cut into build / tune / test per
  bin; ``knows_and_says`` papers are the **already_right** set; a seeded sample of ``does_not_know``
  papers is the **unknown** set.

``make`` writes data/splits/<name>/split.csv and card.json. Splits are made only here
(scripts/split/make.py); a split is frozen once a run has used it, and new settings get a new name.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pandas as pd

from ...authorship.names import author_keys, scored_names
from ...authorship.papers import load_candidate_papers
from ...common.config import ConfigError, check_keys, load_config
from ...common.files import sha256_file
from ...common.runs import today
from ...common.upstream import check_upstream
from ..filter.results import DOES_NOT_KNOW, KNOWS_AND_SAYS, load_paper_groups
from ..label.results import GROUP_COLUMN, GROUP_COLUMNS, KNOWN, load_labels
from ..prepare.results import load_mc_team, mc_team_file, papers_file
from .blocks import KEY_NAME, block_keys, find_blocks, leakage_share
from .checks import check_label_run, few_known_note
from .fractions import check_group_fractions, part_rule
from .parts import assign_parts
from .results import (ALREADY_RIGHT, CARD_FILE, COLUMNS, EXTRA, PART_COLUMNS, PARTS, SPLIT_FILE, TEST, V1_UNKNOWN,
                      part_column, split_dir, summary)

GROUP_RULE = {
    "build, tune, test": "group_strict == <group>, split per citation bin (sorted ids, seeded shuffle, cut by fractions)",
    ALREADY_RIGHT: f"group == {KNOWS_AND_SAYS}",
    V1_UNKNOWN: f"a seeded sample of n_unknown papers with group == {DOES_NOT_KNOW}",
}
# The keys of base.yaml -> split, each read below (``fractions`` and the last four: the v1 path; ``label_bins``,
# ``group_fractions``, ``min_test_known``: the label-run path); a missing or unknown key stops the run (CFG-I9).
# GROUP_COLUMN / GROUP_COLUMNS (label/results.py): the label column the groups come from, ``group`` (the plain
# rule, the default) or ``group_tight`` (the tightened rule; plan v3 1.4 and 9b).
SPLIT_KEYS = ("fractions", "label_bins", "group_fractions", "min_test_known", "source_run", "group", "bins", "n_unknown")


def split_section() -> dict:
    """base.yaml -> split, checked: every key of SPLIT_KEYS there and no other (ConfigError), so no setting of
    either path has a second default in code."""
    s = check_keys(load_config().get("split"), SPLIT_KEYS, "config/base.yaml -> split")
    missing = [f"split.{k}" for k in SPLIT_KEYS if k not in s]
    if missing:
        raise ConfigError(f"config/base.yaml lacks {missing}")
    return s


# ── from a filter run (v1) ──────────────────────────────────────────────────

def split_settings() -> dict:
    """The settings of a split from a filter run: base.yaml -> split (its v1 keys), plus the seed."""
    s = split_section()
    return {"source_run": s["source_run"], "bins": s["bins"], "group": s["group"],
            "fractions": dict(s["fractions"]), "seed": load_config()["seed"], "n_unknown": s["n_unknown"]}


def source_groups(run: str | Path | None = None) -> pd.DataFrame:
    """The paper groups of the filter run named in base.yaml -> split.source_run (or of ``run``)."""
    return load_paper_groups(run or split_section()["source_run"])


def _in_bins(df: pd.DataFrame, bins, column: str = "citation_bin") -> pd.DataFrame:
    if bins is None or (isinstance(bins, str) and bins.lower() == "all"):
        return df
    return df[df[column].isin(list(bins))]


def stratified_split(paper_ids_by_bin: dict[str, list[str]], fractions: dict[str, float],
                     seed: int) -> dict[str, str]:
    """``{paper_id: split}``. Inside every bin the ids are sorted, shuffled with
    the seed and cut into build / tune / test in that order, so the same
    inputs always give the same split."""
    assert abs(sum(fractions.get(s, 0) for s in PARTS) - 1) < 1e-6, "fractions must sum to 1"
    out = {}
    for b in sorted(paper_ids_by_bin):
        ids = sorted(paper_ids_by_bin[b])
        random.Random(f"{seed}-{b}").shuffle(ids)
        n = len(ids)
        n_build = round(n * fractions["build"])
        n_tune = round(n * fractions["tune"])
        for i, pid in enumerate(ids):
            out[pid] = "build" if i < n_build else "tune" if i < n_build + n_tune else "test"
    return out


def make_split(groups: pd.DataFrame | None = None, bins=None, fractions: dict | None = None,
               seed: int | None = None, group: str | None = None, n_unknown: int | None = None) -> pd.DataFrame:
    """One row per selected paper: paper_id, bin, split (build/tune/test/already_right/unknown)."""
    s = split_settings()
    groups = source_groups() if groups is None else groups
    bins = s["bins"] if bins is None else bins
    fractions = fractions or s["fractions"]
    seed = s["seed"] if seed is None else seed
    group = group or s["group"]
    n_unknown = s["n_unknown"] if n_unknown is None else n_unknown

    df = _in_bins(groups, bins)
    target = df[df["group_strict"] == group]
    by_bin = {b: g["paper_id"].tolist() for b, g in target.groupby("citation_bin")}
    split = stratified_split(by_bin, fractions, seed)
    rows = [{"paper_id": pid, "bin": b, "split": split[pid]}
            for b, ids in sorted(by_bin.items()) for pid in sorted(ids)]

    right = df[df["group"] == KNOWS_AND_SAYS]
    rows += [{"paper_id": r.paper_id, "bin": r.citation_bin, "split": ALREADY_RIGHT} for r in right.itertuples()]

    unknown = sorted(df[df["group"] == DOES_NOT_KNOW]["paper_id"].tolist())
    random.Random(f"{seed}-negative").shuffle(unknown)       # the seed text of split v1, kept so v1 rebuilds exactly
    bins_of = df.set_index("paper_id")["citation_bin"]
    rows += [{"paper_id": pid, "bin": bins_of[pid], "split": V1_UNKNOWN} for pid in sorted(unknown[:n_unknown])]

    out = pd.DataFrame(rows, columns=list(COLUMNS))
    assert out["paper_id"].is_unique
    return out


# ── from a label run (plan v3) ──────────────────────────────────────────────

def label_split_settings(label_run: str, group_column: str = GROUP_COLUMN) -> dict:
    """The settings of a split from a label run: the label column the groups come from (``group_column``,
    one of GROUP_COLUMNS), the bins (split.label_bins), the fractions of every group (split.group_fractions,
    ``check_group_fractions``), the minimum of known test papers before a note (plan 9b), the block key, the seed, and
    the sha256 of the papers file whose authors give the blocks."""
    if group_column not in GROUP_COLUMNS:
        raise ConfigError(f"group_column must be one of {GROUP_COLUMNS}, got {group_column!r}")
    s = split_section()
    return {"source_run": label_run, "label_run": label_run, "group_column": group_column, "bins": s["label_bins"],
            "fractions": check_group_fractions(s["group_fractions"]),
            "min_test_known": int(s["min_test_known"]), "block_key": KEY_NAME, "seed": load_config()["seed"],
            "papers_sha256": sha256_file(papers_file())}


def load_authors() -> dict[str, list[str]]:
    """``{paper_id: authors}`` of every paper (data/prepared/papers_9108.csv, through its owner
    authorship/papers.load_candidate_papers)."""
    return {p["paper_id"]: p["authors"] for p in load_candidate_papers()}


def load_false_lists() -> dict[str, list[list[str]]] | None:
    """``{paper_id: the three false lists of its team item, as the question shows them}`` from
    data/prepared/mc_team.jsonl (the first LIST_CAP names of each, ``names.scored_names``: a longer list is shown
    with "et al.", and its later names were never seen; plan v3 section 3), or None while that file is not built
    (the negatives leakage share is then unknown)."""
    if not mc_team_file().exists():
        return None
    return {pid: [scored_names(o) for o in it["options"][1:]] for pid, it in load_mc_team().items()}


def make_split_from_labels(labels: pd.DataFrame, authors: dict[str, list[str]], fractions: dict[str, dict],
                           seed: int, bins=None, false_lists: dict[str, list[list[str]]] | None = None,
                           group_column: str = GROUP_COLUMN) -> tuple[pd.DataFrame, dict]:
    """The split table (paper_id, citation_bin, group, block_id, part; only the groups ``fractions`` lists) and
    what the card records about it (sizes per bin x group x part and the same as fractions achieved
    -- every part of the group's fractions, 0.0 when none -- the largest block, the two leakage
    shares: test papers sharing surname + initial, any field, with the true list of a build paper, and
    with a shown false list of a build paper's team item -- ``false_lists``, None = unknown, recorded as null --
    the known test papers, and ``n_no_part``: the papers of each group without fractions, left out). ``group_column``:
    the label column the groups come from (``group``, or ``group_tight`` for the tightened rule); the table's ``group``
    column holds its values."""
    if group_column not in labels.columns:
        raise KeyError(f"the label run has no column {group_column!r} (choose from {GROUP_COLUMNS})")
    labels = labels.assign(group=labels[group_column])
    df = _in_bins(labels[labels["group"].isin(list(fractions))], bins)[["paper_id", "citation_bin", "field", "group"]].copy()
    missing = [p for p in df["paper_id"] if p not in authors]
    if missing:
        raise KeyError(f"{len(missing)} labelled papers have no authors (first: {missing[0]})")
    keyed = {r.paper_id: block_keys(authors[r.paper_id], r.field) for r in df.itertuples(index=False)}
    block_of = find_blocks(keyed)
    df["block_id"] = df["paper_id"].map(block_of)
    part_of = assign_parts(df, fractions, seed)
    df["part"] = df["paper_id"].map(part_of)
    order = {b: i for i, b in enumerate(load_config()["prepare"]["bins"])}
    df = df.assign(_o=df["citation_bin"].map(lambda b: order.get(b, len(order)))).sort_values(["_o", "paper_id"])
    out = df[list(PART_COLUMNS)].reset_index(drop=True)
    sizes: dict = {}
    for (b, g, p), n in out.groupby(["citation_bin", "group", "part"], sort=False).size().items():
        sizes.setdefault(b, {}).setdefault(g, {})[p] = int(n)
    achieved = {b: {g: {p: parts.get(p, 0) / sum(parts.values()) for p in PARTS if p in fractions[g]}
                    for g, parts in groups.items()} for b, groups in sizes.items()}
    counts = out["block_id"].value_counts()
    largest = int(counts[counts == counts.max()].index.min())      # the lowest id among the largest blocks
    plain = {p: author_keys(authors[p]) for p in part_of}
    leak = leakage_share(part_of, plain)
    if false_lists is None:
        leak_neg = math.nan
    else:
        leak_neg = leakage_share(part_of, plain, source_keys_of=lambda p: set().union(
            *(author_keys(names) for names in false_lists.get(p, []))))
    info = {"sizes": sizes, "fractions_achieved": achieved,
            "largest_block": {"block_id": largest, "size": int(counts.max()), "n_blocks": int(len(counts))},
            "leakage_share": None if math.isnan(leak) else leak,
            "leakage_share_negatives": None if math.isnan(leak_neg) else leak_neg,
            "n_no_part": {g: int(n) for g, n in labels.loc[~labels["group"].isin(list(fractions)), "group"].value_counts().sort_index().items()},
            f"n_test_{KNOWN}": int(((out["group"] == KNOWN) & (out["part"] == TEST)).sum())}
    return out, info


# ── writing ─────────────────────────────────────────────────────────────────

def split_card(name: str, settings: dict, df: pd.DataFrame, split_csv: Path, created: str | None = None,
               info: dict | None = None) -> dict:
    """card.json of a split: how it was made (source run, fractions, seed, rules) and what it holds."""
    col = part_column(df)
    counts = df[col].value_counts()
    parts = PARTS if col == "part" else (*PARTS, *EXTRA)
    return {"name": name, "created": created or today(), **settings,
            "group_rule": part_rule(settings["fractions"]) if col == "part" else GROUP_RULE,
            "counts": {k: int(counts.get(k, 0)) for k in parts}, **(info or {}),
            "split_sha256": sha256_file(split_csv)}


def write_split(df: pd.DataFrame, name: str, settings: dict | None = None, out_dir: Path | None = None,
                created: str | None = None, info: dict | None = None) -> Path:
    """Write ``split.csv`` and ``card.json`` into data/splits/<name>/ (or ``out_dir``). Returns the folder."""
    out_dir = Path(out_dir) if out_dir else split_dir(name)
    out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / SPLIT_FILE
    df.to_csv(f, index=False)
    card = split_card(name, settings or split_settings(), df, f, created, info)
    (out_dir / CARD_FILE).write_text(json.dumps(card, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_dir


def make(name: str, out_dir: str | Path | None = None, label_run: str | None = None,
         authors: dict[str, list[str]] | None = None, allow_failed_checks: bool = False,
         false_lists: dict[str, list[list[str]]] | None | bool = False, group_column: str = GROUP_COLUMN,
         allow_failed_floor_check: bool = False) -> Path:
    """Create the split ``name`` (the entry point of scripts/split/make.py): from the label run
    ``label_run`` (plan v3; ``group_column`` = the label column the groups come from, ``group`` or
    ``group_tight``, recorded in the card; the label run is checked first, checks.check_label_run), else from
    base.yaml -> split (a filter run, the v1 way). An existing split is never overwritten: choose a new name for
    new settings. ``false_lists``: the build papers' false lists for the negatives leakage share (False = read
    data/prepared/mc_team.jsonl, None = unknown). The known test papers under every group column of the label run are
    printed and recorded (``test_known``), with a note when one is under split.min_test_known (plan 9b)."""
    target = Path(out_dir) if out_dir else split_dir(name)
    if (target / SPLIT_FILE).exists():
        raise SystemExit(f"{target / SPLIT_FILE} already exists. A split is frozen once made; use a new --name.")
    if label_run:
        settings = {**label_split_settings(label_run, group_column), "allow_failed_checks": bool(allow_failed_checks),
                    "allow_failed_floor_check": bool(allow_failed_floor_check)}
        _, floor = check_label_run(label_run, group_column, settings["papers_sha256"], allow_failed_checks,
                                   allow_failed_floor_check)
        if false_lists is False:
            false_lists = load_false_lists()
        labels, authors = load_labels(label_run), authors or load_authors()
        df, info = make_split_from_labels(labels, authors, settings["fractions"], settings["seed"], settings["bins"],
                                          false_lists, group_column)
        test_known = {c: info[f"n_test_{KNOWN}"] if c == group_column else
                      make_split_from_labels(labels, authors, settings["fractions"], settings["seed"], settings["bins"], None, c)[1][f"n_test_{KNOWN}"]
                      for c in GROUP_COLUMNS if c in labels.columns}
        note = few_known_note(test_known, group_column, settings["min_test_known"])
        info = {**info, "floor_check": floor, f"test_{KNOWN}": test_known, f"test_{KNOWN}_note": note}
        out = write_split(df, name, settings, out_dir=target, info=info)
        print(f"split {name!r} from {label_run} (groups: column {group_column!r}) -> {out}; largest block {info['largest_block']['size']} papers; "
              f"leakage share {info['leakage_share']} (negatives: {info['leakage_share_negatives']}); "
              f"papers without a part: {info['n_no_part'] or 'none'}; known test papers {test_known}")
        if note:
            print(f"NOTE: {note}")
    else:
        settings = split_settings()
        check_upstream(settings["source_run"], None)      # the filter run exists and is complete
        df = make_split()
        out = write_split(df, name, settings, out_dir=target)
        print(f"split {name!r} from {settings['source_run']} -> {out}")
    print(summary(df))
    return out
