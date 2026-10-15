"""Split: choose the papers for steering once, so every later run uses the same papers. Two paths:

* **from a label run** (plan v3; ``--label-run``): every labelled paper but the excluded ones, the groups
  read from the column ``--group-column`` names (``group``, or ``group_tight`` for the tightened rule). Targets
  are cut per citation bin into build / tune / test (50 / 10 / 40 %), guard and control papers into
  tune / test (50 / 50 %). Whole **blocks** (papers whose authors share surname + first initial +
  field, stages/split/blocks.py) go to one part, greedily (stages/split/parts.py). A label run whose
  checks failed (``checks_passed`` false in its run.json) is refused unless ``allow_failed_checks``
  is given; the card records that flag.
* **from a filter run** (split v1, kept so v1 rebuilds byte for byte): ``knows_but_cant_say`` papers
  (strict rule, stages/filter/groups.py) in the configured bins are cut into build / tune / test per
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

from ...authorship.names import author_keys
from ...authorship.papers import PAPERS_FILE
from ...common.config import ConfigError, load_config, prepared_dir
from ...common.files import sha256_file
from ...common.runs import UpstreamError, read_run_card, today
from ...common.upstream import check_upstream
from ..filter.results import load_paper_groups
from ..label.results import CONTROL, EXCLUDED, GROUP_COLUMN, GROUP_COLUMNS, GUARD, TARGET, load_labels
from ..prepare.results import load_mc_team, mc_team_file
from .blocks import KEY_NAME, block_keys, find_blocks, leakage_share
from .parts import PARTS, assign_parts
from .results import (ALREADY_RIGHT, CARD_FILE, COLUMNS, EXTRA, PART_COLUMNS, SPLIT_FILE, SPLITS, UNKNOWN,
                      split_dir, summary)

GROUP_RULE = {
    "build, tune, test": "group_strict == <group>, split per citation bin (sorted ids, seeded shuffle, cut by fractions)",
    ALREADY_RIGHT: "group == knows_and_says",
    UNKNOWN: "a seeded sample of n_unknown papers with group == does_not_know",
}
PART_RULE = {
    TARGET: "build / tune / test per citation bin by split.fractions; whole blocks in one part",
    GUARD: "tune / test per citation bin by split.other_fractions (never build)",
    CONTROL: "the same as guard",
    EXCLUDED: "no part (not in split.csv)",
}
# GROUP_COLUMN / GROUP_COLUMNS (label/results.py): the label column the groups come from, ``group`` (the plain
# rule, the default) or ``group_tight`` (the tightened rule; plan v3 1.4 and 9b), chosen with --group-column.


# ── from a filter run (v1) ──────────────────────────────────────────────────

def split_settings() -> dict:
    """The settings of a split from a filter run: base.yaml -> split, plus the seed."""
    cfg = load_config()
    s = cfg["split"]
    return {"source_run": s["source_run"], "bins": s["bins"], "group": s.get("group", "knows_but_cant_say"),
            "fractions": dict(s["fractions"]), "seed": cfg["seed"], "n_unknown": s.get("n_unknown", 300)}


def source_groups(run: str | Path | None = None) -> pd.DataFrame:
    """The paper groups of the filter run named in base.yaml -> split.source_run (or of ``run``)."""
    return load_paper_groups(run or load_config()["split"]["source_run"])


def _in_bins(df: pd.DataFrame, bins, column: str = "citation_bin") -> pd.DataFrame:
    if bins is None or (isinstance(bins, str) and bins.lower() == "all"):
        return df
    return df[df[column].isin(list(bins))]


def stratified_split(paper_ids_by_bin: dict[str, list[str]], fractions: dict[str, float],
                     seed: int) -> dict[str, str]:
    """``{paper_id: split}``. Inside every bin the ids are sorted, shuffled with
    the seed and cut into build / tune / test in that order, so the same
    inputs always give the same split."""
    assert abs(sum(fractions.get(s, 0) for s in SPLITS) - 1) < 1e-6, "fractions must sum to 1"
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

    right = df[df["group"] == "knows_and_says"]
    rows += [{"paper_id": r.paper_id, "bin": r.citation_bin, "split": ALREADY_RIGHT} for r in right.itertuples()]

    unknown = sorted(df[df["group"] == "does_not_know"]["paper_id"].tolist())
    random.Random(f"{seed}-negative").shuffle(unknown)       # the seed text of split v1, kept so v1 rebuilds exactly
    bins_of = df.set_index("paper_id")["citation_bin"]
    rows += [{"paper_id": pid, "bin": bins_of[pid], "split": UNKNOWN} for pid in sorted(unknown[:n_unknown])]

    out = pd.DataFrame(rows, columns=list(COLUMNS))
    assert out["paper_id"].is_unique
    return out


# ── from a label run (plan v3) ──────────────────────────────────────────────

def label_split_settings(label_run: str, group_column: str = GROUP_COLUMN) -> dict:
    """The settings of a split from a label run: the label column the groups come from (``group_column``,
    one of GROUP_COLUMNS), the fractions of base.yaml -> split (``fractions`` for targets, ``other_fractions``
    for guard and control), the block key, the seed, every bin. A missing key of base.yaml stops the run."""
    if group_column not in GROUP_COLUMNS:
        raise ConfigError(f"group_column must be one of {GROUP_COLUMNS}, got {group_column!r}")
    cfg = load_config()
    s = cfg.get("split") or {}
    missing = [f"split.{k}" for k in ("fractions", "other_fractions") if k not in s] + (["seed"] if "seed" not in cfg else [])
    if missing:
        raise ConfigError(f"config/base.yaml lacks {missing}")
    other = dict(s["other_fractions"])
    return {"source_run": label_run, "label_run": label_run, "group_column": group_column, "bins": "all",
            "fractions": {TARGET: dict(s["fractions"]), GUARD: other, CONTROL: dict(other)},
            "block_key": KEY_NAME, "seed": cfg["seed"]}


def load_authors() -> dict[str, list[str]]:
    """``{paper_id: authors}`` of every paper (data/prepared/papers_9108.csv)."""
    df = pd.read_csv(prepared_dir() / PAPERS_FILE, dtype={"paper_id": str})
    return {pid: json.loads(a) for pid, a in zip(df["paper_id"], df["authors_json"])}


def load_false_lists() -> dict[str, list[list[str]]] | None:
    """``{paper_id: the three false lists of its team item}`` from data/prepared/mc_team.jsonl, or
    None while that file is not built (the negatives leakage share is then unknown)."""
    if not mc_team_file().exists():
        return None
    return {pid: [list(o) for o in it["options"][1:]] for pid, it in load_mc_team().items()}


def check_label_run(label_run: str | Path, allow_failed_checks: bool = False) -> Path:
    """The label run's folder after ``check_upstream`` and the check of its checks: a run whose
    run.json does not say ``checks_passed: true`` (the known-positive and letter-mass checks) is
    refused unless ``allow_failed_checks``; then a warning says the split rests on suspect labels."""
    run_dir = check_upstream(label_run, None)
    passed = (read_run_card(run_dir) or {}).get("checks_passed")
    if passed is not True:
        msg = (f"label run {label_run} did not pass its checks (checks_passed: {passed!r}; see its run.json -> checks)"
               if passed is False else f"label run {label_run} records no checks_passed in its run.json")
        if not allow_failed_checks:
            print(f"WARNING: {msg}. Stopping (--allow-failed-checks splits it anyway).")
            raise UpstreamError(msg)
        print(f"WARNING: {msg}; --allow-failed-checks given: the split rests on suspect labels")
    return run_dir


def make_split_from_labels(labels: pd.DataFrame, authors: dict[str, list[str]], fractions: dict[str, dict],
                           seed: int, bins=None, false_lists: dict[str, list[list[str]]] | None = None,
                           group_column: str = GROUP_COLUMN) -> tuple[pd.DataFrame, dict]:
    """The split table (paper_id, citation_bin, group, block_id, part; excluded papers left out) and
    what the card records about it (sizes per bin x group x part and the same as fractions achieved
    -- every part of the group's fractions, 0.0 when none -- the largest block, the two leakage
    shares: test papers sharing surname + initial, any field, with the true list of a build paper, and
    with a false list of a build paper's team item -- ``false_lists``, None = unknown, recorded as null).
    ``group_column``: the label column the groups come from (``group``, or ``group_tight`` for the
    tightened rule); the table's ``group`` column holds its values."""
    if group_column not in labels.columns:
        raise KeyError(f"the label run has no column {group_column!r} (choose from {GROUP_COLUMNS})")
    labels = labels.assign(group=labels[group_column])
    df = _in_bins(labels[labels["group"] != EXCLUDED], bins)[["paper_id", "citation_bin", "field", "group"]].copy()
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
            "n_excluded": int((labels["group"] == EXCLUDED).sum())}
    return out, info


# ── writing ─────────────────────────────────────────────────────────────────

def split_card(name: str, settings: dict, df: pd.DataFrame, split_csv: Path, created: str | None = None,
               info: dict | None = None) -> dict:
    """card.json of a split: how it was made (source run, fractions, seed, rules) and what it holds."""
    col = "part" if "part" in df.columns else "split"
    counts = df[col].value_counts()
    parts = SPLITS if col == "part" else (*SPLITS, *EXTRA)
    return {"name": name, "created": created or today(), **settings,
            "group_rule": PART_RULE if col == "part" else GROUP_RULE,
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
         false_lists: dict[str, list[list[str]]] | None | bool = False, group_column: str = GROUP_COLUMN) -> Path:
    """Create the split ``name`` (the entry point of scripts/split/make.py): from the label run
    ``label_run`` (plan v3; ``group_column`` = the label column the groups come from, ``group`` or
    ``group_tight``, recorded in the card), else from base.yaml -> split (a filter run, the v1 way). An
    existing split is never overwritten: choose a new name for new settings. ``false_lists``: the build
    papers' false lists for the negatives leakage share (False = read data/prepared/mc_team.jsonl, None =
    unknown)."""
    target = Path(out_dir) if out_dir else split_dir(name)
    if (target / SPLIT_FILE).exists():
        raise SystemExit(f"{target / SPLIT_FILE} already exists. A split is frozen once made; use a new --name.")
    if label_run:
        settings = {**label_split_settings(label_run, group_column), "allow_failed_checks": bool(allow_failed_checks)}
        check_label_run(label_run, allow_failed_checks)   # exists, complete, checks passed (or allowed)
        if false_lists is False:
            false_lists = load_false_lists()
        df, info = make_split_from_labels(load_labels(label_run), authors or load_authors(), settings["fractions"],
                                          settings["seed"], settings["bins"], false_lists, group_column)
        out = write_split(df, name, settings, out_dir=target, info=info)
        print(f"split {name!r} from {label_run} (groups: column {group_column!r}) -> {out}; largest block {info['largest_block']['size']} papers; "
              f"leakage share {info['leakage_share']} (negatives: {info['leakage_share_negatives']}); "
              f"{info['n_excluded']} excluded papers left out")
    else:
        settings = split_settings()
        check_upstream(settings["source_run"], None)      # the filter run exists and is complete
        df = make_split()
        out = write_split(df, name, settings, out_dir=target)
        print(f"split {name!r} from {settings['source_run']} -> {out}")
    print(summary(df))
    return out
