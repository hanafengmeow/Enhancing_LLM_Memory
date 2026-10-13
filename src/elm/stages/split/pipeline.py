"""Split (between Step 1 and Step 1.5): choose the papers for steering from the groups of one filter
run and split them once, so every later run uses the same papers.

* ``knows_but_cant_say`` papers (by the strict rule, see stages/filter/groups.py) in
  the configured citation bins are split into **build** (vectors are made from
  them), **tune** (pick layer and alpha) and **test** (report), stratified by
  citation bin, with a fixed seed.
* ``knows_and_says`` papers in the same bins are the **already_right** set:
  steering must not break what already works.
* A seeded sample of ``does_not_know`` papers (same bins) is the **unknown**
  set, needed only for the old-style baseline vector (Step 2).

``make`` writes data/splits/<name>/split.csv and card.json (settings from
base.yaml -> split). Splits are made only here (scripts/split/make.py); a
split is frozen once a run has used it, and new settings get a new name.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd

from ...common.config import load_config
from ...common.files import sha256_file
from ...common.runs import check_upstream, today
from ..filter.results import load_paper_groups
from .results import ALREADY_RIGHT, CARD_FILE, COLUMNS, EXTRA, SPLIT_FILE, SPLITS, UNKNOWN, split_dir, summary

GROUP_RULE = {
    "build, tune, test": "group_strict == <group>, split per citation bin (sorted ids, seeded shuffle, cut by fractions)",
    ALREADY_RIGHT: "group == knows_and_says",
    UNKNOWN: "a seeded sample of n_unknown papers with group == does_not_know",
}


def split_settings() -> dict:
    """The settings of a new split: base.yaml -> split, plus the seed."""
    cfg = load_config()
    s = cfg["split"]
    return {"source_run": s["source_run"], "bins": s["bins"], "group": s.get("group", "knows_but_cant_say"),
            "fractions": dict(s["fractions"]), "seed": cfg["seed"], "n_unknown": s.get("n_unknown", 300)}


def source_groups(run: str | Path | None = None) -> pd.DataFrame:
    """The paper groups of the filter run named in base.yaml -> split.source_run (or of ``run``)."""
    return load_paper_groups(run or load_config()["split"]["source_run"])


def _in_bins(df: pd.DataFrame, bins) -> pd.DataFrame:
    if bins is None or bins == "all" or (isinstance(bins, str) and bins.lower() == "all"):
        return df
    return df[df["citation_bin"].isin(list(bins))]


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


def split_card(name: str, settings: dict, df: pd.DataFrame, split_csv: Path, created: str | None = None) -> dict:
    """card.json of a split: how it was made (source run, bins, group rule, fractions, seed) and what it holds."""
    counts = df["split"].value_counts()
    return {"name": name, "created": created or today(), **settings, "group_rule": GROUP_RULE,
            "counts": {k: int(counts.get(k, 0)) for k in (*SPLITS, *EXTRA)},
            "split_sha256": sha256_file(split_csv)}


def write_split(df: pd.DataFrame, name: str, settings: dict | None = None, out_dir: Path | None = None,
                created: str | None = None) -> Path:
    """Write ``split.csv`` and ``card.json`` into data/splits/<name>/ (or ``out_dir``). Returns the folder."""
    out_dir = Path(out_dir) if out_dir else split_dir(name)
    out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / SPLIT_FILE
    df.to_csv(f, index=False)
    card = split_card(name, settings or split_settings(), df, f, created)
    (out_dir / CARD_FILE).write_text(json.dumps(card, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_dir


def make(name: str, out_dir: str | Path | None = None) -> Path:
    """Create the split ``name`` from base.yaml -> split (the entry point of scripts/split/make.py).
    An existing split is never overwritten: choose a new name for new settings."""
    target = Path(out_dir) if out_dir else split_dir(name)
    if (target / SPLIT_FILE).exists():
        raise SystemExit(f"{target / SPLIT_FILE} already exists. A split is frozen once made; use a new --name.")
    settings = split_settings()
    check_upstream(settings["source_run"], None)          # the filter run exists and is complete
    df = make_split()
    out = write_split(df, name, settings, out_dir=target)
    print(f"split {name!r} from {settings['source_run']} -> {out}")
    print(summary(df))
    return out
