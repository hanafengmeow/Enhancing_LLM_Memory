"""E5 (docs/discussions/analysis/README.md): a partial look at a steer run still being written, read from its N shard
folders (common/shards.py: ``<date>_<model>_<tag>.shard<K>of<N>/``, the same settings on each shard's share of the
papers). The run goes cell by cell (steer/generate.run_order ``by_cell``: a cell = layer x strength x position, its
real vectors, then its controls; the baseline first) and every setting answers all of a shard's papers before the next
starts, so the cells written in every shard can be read with their own controls while the rest is still to come.

A setting is *finished* when every shard holds a row for every paper of its share: the papers the steer run chose from
its split (split/results.papers_of with the parts, groups and limit its run.json records), taken shard by shard
(common/shards.take_shard). A setting still being written in any shard is left out and counted. A cell is finished when
every setting of it in grid.json is (one control missing: the cell is not read). Nothing here concludes: tune ranks the
settings, test confirms them (docs/experiment_design.md steps 6-7).

Per finished setting, group (``all`` and each paper group) and metric: the paired effect against the baseline on the
same papers (steer/results.accumulate_effects, the accumulator of the steer summaries). Per real +v vector of a
finished cell: its rank among the cell's own controls (steer/results.own_controls and rank_among_controls, the rank of
the steer summaries) and among the controls of the same strength and position pooled over the finished cells whose
layer is within ``pool_layers`` of it (the design: 25 controls once the 5 layers are finished), each with the p of a
rank, (rank + 1) / (controls + 1). Per finished cell, its controls' effects, so that a change with the layer can be
seen before the controls are pooled.

Strength = the multiple of the natural norm when the run's alphas are multiples (``alpha_multiples``: the k-th smallest
alpha of a layer is the k-th smallest multiple); else the alpha itself, the same at every layer.

Worked example: shard 1 has written the baseline, the 9 settings of cell (layer 0, x1) and 3 of cell (layer 0, x2);
shards 2-4 have written cell (layer 0, x1) too. Then cell (0, x1) is finished, its 4 vectors are ranked among its 5
controls (rank 0 of 5: p = 1/6) and pooled with no other layer yet (layers 1 and 2 come late in the order); the 3
settings of (0, x2) are counted as being written and left out."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from ...common import runs
from ...common.config import ConfigError
from ...common.files import sha256_file
from ...common.shard_merge import check_identical
from ...common.shards import SHARD_FIELD, shard_dir, shard_of_card, take_shard
from ..split.results import load_split, papers_of, split_file
from ..steer.results import (ANSWERS, BASELINE, CONTROL_KINDS, GRID_FILE, METRICS, PLUS, RANDOM, STAGE as STEER,
                             accumulate_effects, iter_rows, load_grid, own_controls, rank_among_controls)
from ..vectors.results import REAL, SHUFFLED
from .inputs import EntryResult
from .results import ALL, COLUMNS, CONTROLS, E5_CONTROL_COLUMNS, E5_SETTING_COLUMNS, SETTINGS, entry_file


# ── the options and the shard folders ────────────────────────────────────────

def check_options(shards, metrics, pool_layers) -> tuple[int, list[str], int]:
    """The E5 settings checked (ConfigError otherwise): ``shards`` a whole number >= 2, ``metrics`` a non-empty list of
    the panel metrics a steer run in answers mode summarises (steer/results.METRICS), ``pool_layers`` a whole number >= 0."""
    def whole(v):
        return isinstance(v, int) and not isinstance(v, bool)
    if not whole(shards) or shards < 2:
        raise ConfigError(f"shards must be the number of shard folders of the steer run (2 or more), got {shards!r}")
    if not isinstance(metrics, (list, tuple)) or not metrics or [m for m in metrics if m not in METRICS[ANSWERS]]:
        raise ConfigError(f"metrics must be a list of the panel metrics {', '.join(METRICS[ANSWERS])}; got {metrics!r}")
    if not whole(pool_layers) or pool_layers < 0:
        raise ConfigError(f"pool_layers must be a whole number of layers (0 or more), got {pool_layers!r}")
    return shards, list(metrics), pool_layers


def shard_folders(steer_run: str | Path, n: int) -> list[Path]:
    """The N shard folders of a steer run named by its plain reference (``steer/<date>_<model>_<tag>``)."""
    return [shard_dir(runs.resolve_run(steer_run), k, n) for k in range(1, n + 1)]


def check_shard_cards(dirs: list[Path]) -> list[dict]:
    """The run cards of the shards: each exists, is shard K of N of a steer run in answers mode with its grid.json, all
    with the same settings but the shard and the same grid.json (common/shard_merge.check_identical); UpstreamError
    (ShardMergeError for the grid) names the first that is not."""
    n, cards = len(dirs), []
    for k, d in enumerate(dirs, 1):
        card = runs.read_run_card(d)
        if card is None or not (d / GRID_FILE).exists():
            raise runs.UpstreamError(f"shard {k} of {n} has not started (no run.json or {GRID_FILE} in {d})")
        if shard_of_card(card) != (k, n):
            raise runs.UpstreamError(f"{runs.run_ref(d)} is not shard {k} of {n} (its run.json says {card.get(SHARD_FIELD)!r})")
        mode = (card.get("settings") or {}).get("mode")
        if card.get("step") != STEER or mode != ANSWERS:
            raise runs.UpstreamError(f"{runs.run_ref(d)} is not a steer run in mode {ANSWERS!r} (step {card.get('step')!r}, mode {mode!r})")
        diff = runs.settings_diff(cards[0]["settings"], card["settings"], ignore=(SHARD_FIELD,)) if cards else {}
        if diff:
            raise runs.UpstreamError(f"shard {k} of {n} was run with other settings than shard 1 ({', '.join(diff)})")
        cards.append(card)
    check_identical(GRID_FILE, dirs)
    return cards


def shard_papers(settings: dict, n: int, papers: list[dict] | None = None) -> tuple[list[list[str]], dict[str, str], Path]:
    """(each shard's papers, every paper's group, the split file) as the steer run chose them: its split (refused when
    the file's sha256 is not the one run.json records), parts, groups and limit (split/results.papers_of), then shard by
    shard (take_shard). ``papers``: the candidate papers (tests; else data/prepared)."""
    name = settings.get("split_tag")
    if not name or not split_file(name).exists():
        raise runs.UpstreamError(f"the steer run's split {name!r} is not here: its papers cannot be named")
    if sha256_file(split_file(name)) != settings.get("split_sha256"):
        raise runs.UpstreamError(f"split {name!r} is not the file the steer run read (split_sha256 differs)")
    df = load_split(name)
    groups = (settings.get("papers") or {}).get("groups") or sorted(df["group"].unique())
    chosen = papers_of(df, settings["parts"], groups, settings.get("limit"), papers=papers)
    shares = [[p["paper_id"] for p in take_shard(chosen, (k, n))] for k in range(1, n + 1)]
    return shares, {p["paper_id"]: p["group"] for p in chosen}, split_file(name)


def strengths(grid: list[dict], settings: dict) -> dict[str, float]:
    """``{setting id: strength}`` for every pushed setting of the grid (module docstring); UpstreamError when a layer
    holds another number of alphas than the run's multiples (the strengths cannot be named)."""
    g, d = settings.get("grid") or {}, settings.get("defaults") or {}
    pushed = [s for s in grid if s["setting_id"] != BASELINE]
    if isinstance(g.get("alphas", d.get("alphas")), list):
        return {s["setting_id"]: float(s["alpha"]) for s in pushed}
    multiples = sorted(float(m) for m in (g.get("alpha_multiples") or d.get("alpha_multiples") or []))
    levels: dict[tuple, set] = {}
    for s in pushed:
        levels.setdefault((s["layer"], s["position"]), set()).add(float(s["alpha"]))
    out = {}
    for s in pushed:
        alphas = sorted(levels[(s["layer"], s["position"])])
        if len(alphas) != len(multiples):
            raise runs.UpstreamError(f"layer {s['layer']} holds {len(alphas)} alphas but the run's multiples are {multiples}")
        out[s["setting_id"]] = multiples[alphas.index(float(s["alpha"]))]
    return out


# ── reading the rows ─────────────────────────────────────────────────────────

def read_coverage(dirs: list[Path], shares: list[list[str]], metrics) -> tuple[list[dict[str, bytearray]], list[dict], list[dict]]:
    """One pass over every shard's rows (plain or compressed, a torn last line left out: steer/results.iter_rows): per
    shard, setting -> which papers of its share have a row (one byte a paper); the baseline rows (the first per paper);
    per shard the rows read and the repeated (paper, setting) pairs. A row of a paper outside the shard's share refuses
    the look (UpstreamError): the shard did not take the papers its run.json names."""
    coverage, baseline, counts = [], [], []
    for d, share in zip(dirs, shares):
        index = {pid: i for i, pid in enumerate(share)}
        cov: dict[str, bytearray] = {}
        n_rows = n_repeated = 0
        outside: set[str] = set()
        for r in iter_rows(d, ANSWERS):
            n_rows += 1
            i = index.get(r["paper_id"])
            if i is None:
                outside.add(r["paper_id"])
                continue
            marks = cov.setdefault(r["setting_id"], bytearray(len(share)))
            if marks[i]:
                n_repeated += 1
                continue
            marks[i] = 1
            if r["setting_id"] == BASELINE:
                baseline.append({"paper_id": r["paper_id"], **{m: r.get(m) for m in metrics}})
        if outside:
            raise runs.UpstreamError(f"{runs.run_ref(d)} holds rows of {len(outside)} papers outside its share of the split "
                                     f"(e.g. {sorted(outside)[0]}): its papers are not the ones its run.json names")
        coverage.append(cov)
        counts.append({"run": runs.run_ref(d), "status": (runs.read_run_card(d) or {}).get("status"), "n_rows_read": n_rows,
                       "n_repeated": n_repeated})
    return coverage, baseline, counts


def finished_settings(grid: list[dict], coverage: list[dict[str, bytearray]], shares: list[list[str]]) -> set[str]:
    """The settings of the grid with a row for every paper of every shard."""
    return {s["setting_id"] for s in grid
            if all(sum(cov.get(s["setting_id"], b"")) == len(share) for cov, share in zip(coverage, shares))}


def _finished_rows(dirs: list[Path], finished: set[str]):
    return ((r for r in iter_rows(d, ANSWERS) if r["setting_id"] in finished) for d in dirs)


# ── the tables ───────────────────────────────────────────────────────────────

def rank_p(rank: float, n_controls: int) -> float:
    """The p of a rank among controls: (rank + 1) / (controls + 1), so 1 / (m + 1) when the vector beats all m of
    them (5 controls: 1/6; 25: 1/26); NaN without a rank or without controls."""
    return math.nan if n_controls == 0 or math.isnan(rank) else (rank + 1) / (n_controls + 1)


def _ordered(t: pd.DataFrame, metrics, by) -> pd.DataFrame:
    """Rows by group (``all`` first, then the groups by name), metric (as asked), then ``by``; stable."""
    groups = [ALL, *sorted(g for g in set(t["group"]) if g != ALL)]
    key = {"group": groups.index, "metric": list(metrics).index}
    return t.sort_values(["group", "metric", *by], key=lambda c: c.map(key[c.name]) if c.name in key else c,
                         kind="stable").reset_index(drop=True)


def settings_table(stats: dict[str, pd.DataFrame], grid: list[dict], strength: dict[str, float], metrics) -> pd.DataFrame:
    """E5_SETTING_COLUMNS: every finished setting (the baseline first, then the run's order) per group and metric."""
    fields = {g["setting_id"]: g for g in grid}
    order = {sid: i for i, sid in enumerate(fields)}
    rows = [{**fields[r["setting_id"]], "group": group, "metric": r["metric"], "strength": strength.get(r["setting_id"], math.nan),
             "n": int(r["n"]), "mean": r["mean"], "effect": r["effect"], "_order": order[r["setting_id"]]}
            for group, s in stats.items() for r in s.to_dict("records") if r["setting_id"] in fields]
    if not rows:
        return pd.DataFrame(columns=list(E5_SETTING_COLUMNS))
    return _ordered(pd.DataFrame(rows), metrics, ["_order"])[list(E5_SETTING_COLUMNS)]


def finished_cells(grid: list[dict], finished: set[str]) -> list[tuple[int, float, str]]:
    """The (layer, alpha, position) cells whose every setting is finished, in the run's order."""
    cells: dict[tuple, list[str]] = {}
    for s in grid:
        if s["setting_id"] != BASELINE:
            cells.setdefault((int(s["layer"]), float(s["alpha"]), s["position"]), []).append(s["setting_id"])
    return [c for c, ids in cells.items() if all(i in finished for i in ids)]


def _in_cells(settings: pd.DataFrame, cells) -> pd.DataFrame:
    keys = set(cells)
    keep = [(int(L), float(a), p) in keys for L, a, p in zip(settings["layer"], settings["alpha"], settings["position"])]
    return settings[keep]


def cells_table(settings: pd.DataFrame, cells, pool_layers: int, metrics) -> pd.DataFrame:
    """COLUMNS["E5"]: per real +v vector of a finished cell, group and metric, its effect, its rank and p among the
    cell's own controls, and among its own controls of the same strength and position in the finished cells whose layer
    is within ``pool_layers`` of it (its own cell included; ``pooled_layers`` names them)."""
    rows = []
    for (group, metric, strength, position), part in _in_cells(settings, cells).groupby(
            ["group", "metric", "strength", "position"], sort=False):
        real = part[(part["kind"] == REAL) & (pd.to_numeric(part["sign"], errors="coerce") == PLUS)]
        for r in real.to_dict("records"):
            own = own_controls(part, r["method"])
            cell = part.loc[own & (part["layer"] == r["layer"]), "effect"]
            near = part[own & ((part["layer"] - r["layer"]).abs() <= pool_layers)]
            rank_c, rank_n = rank_among_controls(r["effect"], cell.tolist()), rank_among_controls(r["effect"], near["effect"].tolist())
            n_c, n_n = int(cell.notna().sum()), int(near["effect"].notna().sum())
            rows.append({**{k: r[k] for k in ("group", "metric", "position", "strength", "layer", "alpha", "setting_id", "method",
                                              "aggregation", "n", "effect")},
                         "rank_in_cell": rank_c, "n_controls_in_cell": n_c, "p_cell": rank_p(rank_c, n_c),
                         "rank_pooled": rank_n, "n_controls_pooled": n_n, "pooled_layers": ";".join(str(L) for L in sorted(set(near["layer"]))),
                         "p_pooled": rank_p(rank_n, n_n)})
    if not rows:
        return pd.DataFrame(columns=list(COLUMNS["E5"]))
    return _ordered(pd.DataFrame(rows), metrics, ["position", "strength", "layer"])[list(COLUMNS["E5"])]


def controls_table(settings: pd.DataFrame, cells, metrics) -> pd.DataFrame:
    """E5_CONTROL_COLUMNS: per finished cell, group and metric, the effects of its controls (random directions and
    label-shuffled vectors; NaN effects left out): their number, mean, sd, smallest, largest, and the mean of each kind."""
    rows = []
    for (group, metric, strength, position, layer), part in _in_cells(settings, cells).groupby(
            ["group", "metric", "strength", "position", "layer"], sort=False):
        e = part.loc[part["kind"].isin(CONTROL_KINDS), "effect"].dropna()
        rnd, shf = (part.loc[part["kind"] == k, "effect"].dropna() for k in (RANDOM, SHUFFLED))
        rows.append({"group": group, "metric": metric, "position": position, "strength": strength, "layer": layer,
                     "alpha": part["alpha"].iat[0], "n_controls": len(e), "control_mean": e.mean() if len(e) else math.nan,
                     "control_sd": e.std(ddof=1) if len(e) > 1 else math.nan, "control_min": e.min() if len(e) else math.nan,
                     "control_max": e.max() if len(e) else math.nan, "random_mean": rnd.mean() if len(rnd) else math.nan,
                     "shuffled_mean": shf.mean() if len(shf) else math.nan})
    if not rows:
        return pd.DataFrame(columns=list(E5_CONTROL_COLUMNS))
    return _ordered(pd.DataFrame(rows), metrics, ["position", "strength", "layer"])[list(E5_CONTROL_COLUMNS)]


# ── the entry ────────────────────────────────────────────────────────────────

def steer_partial(dirs: list[Path], cards: list[dict], metrics, pool_layers: int,
                  papers: list[dict] | None = None) -> tuple[EntryResult, dict, dict[str, Path]]:
    """E5 on the checked shard folders (check_shard_cards): the three tables, the ``partial`` record of run.json (the
    shards read, the settings finished, being written and not started, the finished cells, the papers per group) and
    the files read (the split, each shard's grid.json). UpstreamError when the baseline is not finished in every shard."""
    settings = cards[0]["settings"]
    grid = load_grid(dirs[0])
    shares, groups, split = shard_papers(settings, len(dirs), papers)
    strength = strengths(grid, settings)
    coverage, baseline, counts = read_coverage(dirs, shares, metrics)
    finished = finished_settings(grid, coverage, shares)
    if BASELINE not in finished:
        raise runs.UpstreamError("the baseline is not finished in every shard yet: no effect can be computed")
    stats = accumulate_effects(baseline, _finished_rows(dirs, finished), metrics, groups)
    stats.update(accumulate_effects(baseline, _finished_rows(dirs, finished), metrics, {pid: ALL for pid in groups}))
    table = settings_table(stats, grid, strength, metrics)
    cells = finished_cells(grid, finished)
    written = {sid for cov in coverage for sid in cov}
    ids = [g["setting_id"] for g in grid]
    cell_strength = {(int(g["layer"]), float(g["alpha"]), g["position"]): strength[g["setting_id"]] for g in grid
                     if g["setting_id"] != BASELINE}
    by_group = {g: sum(v == g for v in groups.values()) for g in sorted(set(groups.values()))}
    partial = {"shards": counts, "n_settings": len(ids), "n_finished": len(finished),
               "n_being_written": sum(1 for s in ids if s in written and s not in finished),
               "n_not_started": sum(1 for s in ids if s not in written), "n_cells": len(cell_strength), "n_cells_finished": len(cells),
               "finished_cells": [{"layer": L, "strength": cell_strength[(L, a, p)], "position": p} for L, a, p in cells],
               "n_papers": len(groups), "n_papers_by_group": by_group, "split": settings.get("split_tag")}
    tables = {entry_file("E5"): cells_table(table, cells, pool_layers, metrics), entry_file("E5", SETTINGS): table,
              entry_file("E5", CONTROLS): controls_table(table, cells, metrics)}
    checks = {"n_rows_read": sum(c["n_rows_read"] for c in counts), "n_repeated": sum(c["n_repeated"] for c in counts),
              "n_baseline_papers": len(baseline)}
    files = {"split": split, **{f"grid:shard{k}": d / GRID_FILE for k, d in enumerate(dirs, 1)}}
    return EntryResult(tables, checks=checks), partial, files
