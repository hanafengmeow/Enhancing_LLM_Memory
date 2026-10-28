"""E5 over one or several steer runs read as ONE look (steer_partial.py reads each run): the runs opened and checked
against each other, the layers of one run kept apart from the others', and the three tables of the look.

Several runs (user, 2026-10-22: the A100 run and the H200 run of the same vectors are read as one look, each against
its own baseline, no marking apart from the ``run`` column) must agree on everything but their layers: one model, the
same split (its sha256), the same papers (parts, groups, limit), the same vectors runs and the same strength grid
(alphas and alpha_multiples); otherwise their curves would not be one curve (data.md: upstream runs agree, or the run is
refused). A layer holding a finished cell in two runs is refused (two effects at one layer, no rule to choose); the
settings of a cell not finished in every shard of its run are left out (user, 2026-10-26: "what did not finish is not
shown"), so a cell cut off when one run stopped is no conflict with the run that finished it.

A look reads tune papers only: its intervals resample papers (steer_effects.py), while the evaluate stage resamples
author blocks, which matters on the test part (2,274 known test papers fall in 1,520 blocks, the largest 155); a steer
run whose parts include test is refused (docs/decisions.md, 2026-10-27).

Worked example (the A100 run of 2026-10-26): layer 36 had 6 finished settings but no finished cell, the H200 run had
layer 36 complete; the look takes layer 36 from the H200 run and leaves the A100 run's 6 settings out."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ...common import runs
from ..split.results import TEST
from ..steer.results import BASELINE
from .inputs import EntryResult
from .results import CONTROLS, SETTINGS, entry_file
from .steer_effects import Bootstrap
from .steer_partial import check_shard_cards, read_run, shard_folders
from .steer_tables import cells_table, controls_table, ordered

# What every run of one look must share, read from shard 1's run.json settings (the papers and the grid as nested keys).
AGREE_KEYS = ("split_sha256", ("papers", "parts"), ("papers", "groups"), ("papers", "limit"), "vectors_runs",
              ("grid", "alphas"), ("grid", "alpha_multiples"))


def _setting(settings: dict, key):
    if isinstance(key, tuple):
        return (settings.get(key[0]) or {}).get(key[1])
    return settings.get(key)


def open_runs(items: list[dict]) -> tuple[list[tuple[str, list[Path], list[dict]]], str]:
    """Per item of ``check_steer_runs`` its plain reference (written back into the item), its shard folders and their
    checked cards (check_shard_cards), and the runs' model. UpstreamError when a run reads the test part, or the runs
    differ in their model or in any of AGREE_KEYS (module docstring)."""
    shards, models = [], []
    for item in items:
        dirs = shard_folders(item["run"], item["shards"])
        cards = check_shard_cards(dirs)
        item["run"] = runs.run_ref(runs.resolve_run(item["run"]))
        if TEST in (cards[0]["settings"].get("parts") or []):
            raise runs.UpstreamError(f"{item['run']} reads the test part: a look resamples papers, not author blocks; "
                                     "read a test run with the evaluate stage")
        shards.append((item["run"], dirs, cards))
        models.append(str(cards[0].get("model") or "unknown-model"))
    if len({m.lower() for m in models}) > 1:
        raise runs.UpstreamError(f"the steer runs are of different models {models}: they cannot be read as one look")
    first_run, _, first_cards = shards[0]
    for run, _, cards in shards[1:]:
        for key in AGREE_KEYS:
            a, b = _setting(first_cards[0]["settings"], key), _setting(cards[0]["settings"], key)
            if a != b:
                name = ".".join(key) if isinstance(key, tuple) else key
                raise runs.UpstreamError(f"{first_run} and {run} differ in {name} ({a!r} vs {b!r}): they cannot be read as one look")
    return shards, models[0]


def check_disjoint_layers(cells: dict[str, list[tuple]]) -> None:
    """UpstreamError when a layer holds a finished cell in two runs (``cells`` = {run: its finished cells}). A layer with
    finished settings but no finished cell in one run (a cell cut off when the run stopped) is no conflict: those
    settings are left out of the look (``in_finished_cells``)."""
    seen: dict[int, str] = {}
    for run, cs in cells.items():
        for L in sorted({int(c[0]) for c in cs}):
            if L in seen:
                raise runs.UpstreamError(f"layer {L} is finished in both {seen[L]} and {run}: the runs read as one look must "
                                         "hold different layers (one effect per layer)")
            seen[L] = run


def in_finished_cells(table: pd.DataFrame, cells: list[tuple]) -> pd.DataFrame:
    """The rows of one run's settings table that belong to a finished cell of that run, and its baseline: a setting
    whose cell is not finished has no controls to be judged against and is left out (user, 2026-10-26: "what did not
    finish is not shown")."""
    keys = {(int(L), float(a), p) for L, a, p in cells}
    keep = [sid == BASELINE or (int(L), float(a), p) in keys
            for sid, L, a, p in zip(table["setting_id"], table["layer"], table["alpha"], table["position"])]
    return table[keep]


def look(shards: list[tuple[str, list[Path], list[dict]]], metrics, pool_layers: int, settings: dict,
         papers: list[dict] | None = None) -> tuple[EntryResult, dict, dict[str, Path]]:
    """E5 on the opened runs (``shards`` = per run its plain reference, its folders and their cards, ``open_runs``): the
    three tables, the ``partial`` record of run.json (per run under ``runs``: the shards read, the settings finished,
    being written and not started, the finished cells, the papers per group; the totals over the runs at the top, every
    finished cell with its run) and the files read; the intervals from the run's ``settings`` (n_bootstrap, bootstrap_seed,
    ci_level: base.yaml analysis, as run.json records them). UpstreamError when a baseline is not finished in every shard,
    or a layer holds a finished cell in two runs. Settings outside a finished cell are left out."""
    boot = Bootstrap(int(settings["n_bootstrap"]), int(settings["bootstrap_seed"]), float(settings["ci_level"]))
    tables, cells, partials, files = {}, {}, [], {}
    for run, dirs, cards in shards:
        table, finished, partial, read = read_run(run, dirs, cards, metrics, boot, papers)
        tables[partial["run"]], cells[partial["run"]] = in_finished_cells(table, finished), finished
        partials.append(partial)
        files.update(read)
    check_disjoint_layers(cells)
    settings = ordered(pd.concat(tables.values(), ignore_index=True), metrics, [])   # the runs in order within group and metric
    totals = {k: sum(p[k] for p in partials) for k in ("n_settings", "n_finished", "n_being_written", "n_not_started", "n_cells", "n_cells_finished")}
    partial = {"runs": [{k: v for k, v in p.items() if k != "checks"} for p in partials], **totals,
               "finished_cells": [c for p in partials for c in p["finished_cells"]]}
    checks = {k: sum(p["checks"][k] for p in partials) for k in ("n_rows_read", "n_repeated", "n_baseline_papers")}
    out = {entry_file("E5"): cells_table(settings, cells, pool_layers, metrics), entry_file("E5", SETTINGS): settings,
           entry_file("E5", CONTROLS): controls_table(settings, cells, metrics)}
    return EntryResult(out, checks=checks), partial, files
