"""The study's settings and its pinned, read-only sources (design note 2026-12-18_selector_v3_inputs.md, "Snapshot and
keys").

    load_config       config/selector_v3b/selector_v3b.yaml, every key checked
    load_cells        the recognition inventory (selector_v3_sources.csv): one row per task, model, K and signal
    complete_cells    the cells whose every shard has a complete card, a verified pair of files and, for B, a pool
                      identical to A's; require_complete refuses any other cell (UnavailableCell): a partial or
                      missing run is unavailable, never a zero and never a negative
    load_evidence     the file index (selector_v3_evidence.csv): root, relative file, bytes, sha256
    cell_files        a cell's shard files, taken from the index (exact names, never a smoke run)
    root / verified   a source root on this machine; a file of it, returned only when its bytes and sha256 are the
                      pinned ones

Nothing here writes to a source root, and no absolute path of this machine is stored: files are named by root and
relative path.
"""

from __future__ import annotations

import csv
import os
import re
from pathlib import Path

import yaml
from shared_core.common.config import check_keys
from shared_core.common.files import sha256_file

FOLDER = Path(__file__).resolve().parents[3]                    # experimental/
CONFIG_DIR = FOLDER / "config" / "selector_v3b"
CONFIG_FILE = CONFIG_DIR / "selector_v3b.yaml"
CONFIG_KEYS = {
    None: ("schema", "sources_csv", "evidence_csv", "roots", "split", "v2", "a_interface", "a_views", "b1", "b2", "popqa",
           "b3", "smoke"),
    "sources_csv": ("file", "sha256"), "evidence_csv": ("file", "sha256"),
    "roots": ("worktrees", "inventory"), "split": ("root", "file", "sha256", "counts"),
    "v2": ("source_commit", "source_root", "source_dir", "source_sha256", "max_challengers",
           "allow_equal_frequency", "feature_sets", "bundles"),
    "b1": ("prefix_shares",), "b2": ("group_size", "seed", "reply_format", "empty_reply", "wilson_z"),
    "popqa": ("text_ids", "scoring_ids", "split_version", "source_commit", "root", "dir", "chunk_items"), "a_interface": ("current", "versions"),
    "a_views": ("root", "dir", "schema", "chunk_items", "cells"),
    "b3": ("gaps", "loo_min_extra_frequency", "add_levels", "add_min_frequency", "delete_levels",
           "delete_frequency", "tie_gap", "top_filter_prob_sizes", "top_filter_freq_sizes", "cutoffs"),
    "smoke": ("model", "tag", "bundle", "papers", "b_cell", "b_shard"),
}
INT_COLUMNS = ("K", "expected_shards", "complete_cards", "indexed_pairs", "local_hash_pairs", "items_on_cards",
               "rows_on_cards", "verified_pairs", "ab_identical_items")
SHARD = re.compile(r"(?:-s|\.shard)(\d+)of(\d+)$")


class SourceError(RuntimeError):
    """A pinned source file is missing or is not the pinned bytes."""


class UnavailableCell(RuntimeError):
    """A recognition cell that is missing or partial: unavailable, never a zero."""


def load_config() -> dict:
    """The study's settings; a missing or unknown key at any checked level is refused."""
    cfg = yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8"))
    for section, keys in CONFIG_KEYS.items():
        part = cfg if section is None else cfg[section]
        check_keys(part, keys, f"{CONFIG_FILE.name}{'' if section is None else ':' + section}")
        missing = [k for k in keys if k not in part]
        if missing:
            raise KeyError(f"{CONFIG_FILE.name}{'' if section is None else ':' + section}: missing {missing}")
    check_nested(cfg)
    return cfg


def check_nested(cfg: dict) -> None:
    """The settings one level further down whose keys are fixed: each root's entry, the split's counts, the three
    V2 feature sets, the smoke check's B cell. KeyError names the section and the key that is unknown or missing."""
    fixed = {**{f"roots.{name}": (entry, ("env", "default"), ("env",)) for name, entry in cfg["roots"].items()},
             "split.counts": (cfg["split"]["counts"], ("build", "tune", "test"), ("build", "tune", "test")),
             "v2.feature_sets": (cfg["v2"]["feature_sets"], ("freq_a", "freq_a_path", "freq_a_path_span"),
                                 ("freq_a", "freq_a_path", "freq_a_path_span")),
             "smoke.b_cell": (cfg["smoke"]["b_cell"], ("model", "k"), ("model", "k"))}
    for where, (part, allowed, required) in fixed.items():
        unknown, missing = sorted(set(part) - set(allowed)), [k for k in required if k not in part]
        if unknown or missing:
            raise KeyError(f"{CONFIG_FILE.name}:{where}: unknown key(s) {unknown}, missing {missing}")


def _pinned_csv(key: str) -> list[dict]:
    entry = load_config()[key]
    file = CONFIG_DIR / entry["file"]
    if sha256_file(file) != entry["sha256"]:
        raise SourceError(f"{entry['file']}: sha256 {sha256_file(file)[:12]} is not the pinned {entry['sha256'][:12]}")
    with file.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def load_cells() -> list[dict]:
    """The inventory's rows, numbers as int and a blank as None (unchecked); a (task, model, K, signal) held twice is
    refused."""
    rows, seen = [], set()
    for r in _pinned_csv("sources_csv"):
        row = {k: (None if v == "" else int(v)) if k in INT_COLUMNS else v for k, v in r.items()}
        key = (row["task"], row["model"], row["K"], row["signal"])
        if key in seen:
            raise SourceError(f"the inventory holds the cell {key} twice")
        seen.add(key)
        rows.append(row)
    return rows


def is_complete(cell: dict) -> bool:
    """Every expected shard has a complete card and a verified pair of files; a B cell's pools are, item for item,
    its A cell's."""
    n = cell["expected_shards"]
    if not n or cell["complete_cards"] != n or cell["verified_pairs"] != n:     # blank (unchecked) or 0 is not complete
        return False
    return cell["signal"] != "B" or (bool(cell["items_on_cards"])
                                     and cell["ab_identical_items"] == cell["items_on_cards"])


def complete_cells(cells: list[dict], task: str, signal: str) -> list[tuple[str, int]]:
    """The (model, K) of the complete cells of a task and signal, sorted."""
    return sorted((c["model"], c["K"]) for c in cells if c["task"] == task and c["signal"] == signal and is_complete(c))


def require_complete(cells: list[dict], task: str, model: str, k: int, signal: str) -> dict:
    """The inventory row of a complete cell; UnavailableCell for a cell that is missing or partial."""
    found = [c for c in cells if (c["task"], c["model"], c["K"], c["signal"]) == (task, model, k, signal)]
    if not found:
        raise UnavailableCell(f"{task} {model} K{k} {signal}: no run in the inventory (unavailable, not zero)")
    if not is_complete(found[0]):
        c = found[0]
        raise UnavailableCell(f"{task} {model} K{k} {signal}: {c['complete_cards']} of {c['expected_shards']} shards "
                              f"complete, {c['verified_pairs']} verified (partial: unavailable, never a negative)")
    return found[0]


def load_evidence() -> dict[tuple[str, str], tuple[int, str]]:
    """``{(root, relative file): (bytes, sha256)}`` of the file index."""
    return {(r["root"], r["relative_file"]): (int(r["bytes"]), r["sha256"]) for r in _pinned_csv("evidence_csv")}


def cell_files(cell: dict, evidence: dict) -> dict[int, dict[str, tuple]]:
    """``{shard: {file name: (root, relative file, bytes, sha256)}}`` of a cell: the index's files under a folder
    named ``<run_prefix>`` plus an exact shard suffix (``-s<i>of<n>`` or ``.shard<i>of<n>``). A smoke run never
    matches; a shard count other than the cell's is refused."""
    out: dict[int, dict[str, tuple]] = {}
    for (root, rel), (size, sha) in evidence.items():
        folder, name = Path(rel).parent.name, Path(rel).name
        if not folder.startswith(cell["run_prefix"]) or f"/{cell['task']}/" not in f"/{rel}":
            continue
        m = SHARD.fullmatch(folder[len(cell["run_prefix"]):])
        if m and int(m.group(2)) == cell["expected_shards"]:
            out.setdefault(int(m.group(1)), {})[name] = (root, rel, size, sha)
    if out and sorted(out) != list(range(1, cell["expected_shards"] + 1)):
        raise SourceError(f"{cell['run_prefix']}: the index holds shards {sorted(out)}, the cell has "
                          f"{cell['expected_shards']}")
    return out


def root(name: str) -> Path:
    """A source root on this machine: the environment variable the settings name, else its default; ``worktrees``
    without either is the folder that holds this worktree."""
    entry = load_config()["roots"][name]
    value = os.environ.get(entry["env"]) or entry.get("default")
    if value:
        return Path(value).expanduser()
    if name == "worktrees" and FOLDER.parent.parent.name == "worktrees":
        return FOLDER.parent.parent
    raise SourceError(f"source root {name!r}: set {entry['env']}")


def verified(file: str | Path, size: int, sha256: str) -> Path:
    """``file`` when it exists with the pinned bytes and sha256; SourceError otherwise."""
    file = Path(file)
    if not file.is_file():
        raise SourceError(f"{file.name}: missing")
    if file.stat().st_size != size:
        raise SourceError(f"{file.name}: {file.stat().st_size} bytes, the pinned file has {size}")
    if sha256_file(file) != sha256:
        raise SourceError(f"{file.name}: sha256 {sha256_file(file)[:12]} is not the pinned {sha256[:12]}")
    return file


def pinned(root_name: str, relative: str, evidence: dict) -> Path:
    """A file of the index on this machine, verified; SourceError for a file the index does not hold."""
    if (root_name, relative) not in evidence:
        raise SourceError(f"{root_name}:{relative}: not in the file index")
    return verified(root(root_name) / relative, *evidence[(root_name, relative)])
