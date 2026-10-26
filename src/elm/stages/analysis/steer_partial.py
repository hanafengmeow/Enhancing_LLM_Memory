"""E5 (docs/discussions/analysis/README.md): a partial look at one or several steer runs still being written, each
read from its N shard folders (common/shards.py: ``<date>_<model>_<tag>.shard<K>of<N>/``, the same settings on each
shard's share of the papers). A run goes cell by cell (steer/generate.run_order ``by_cell``: a cell = layer x strength
x position, its real vectors, then its controls; the baseline first) and every setting answers all of a shard's papers
before the next starts, so the cells written in every shard can be read with their own controls while the rest is
still to come.

A setting is *finished* when every shard holds a row for every paper of its share: the papers the steer run chose from
its split (split/results.papers_of with the parts, groups and limit its run.json records), taken shard by shard
(common/shards.take_shard). A setting still being written in any shard is left out and counted. A cell is finished when
every setting of it in grid.json is (one control missing: the cell is not read). Nothing here concludes: tune ranks the
settings, test confirms them (docs/experiment_design.md steps 6-7).

Per finished setting, group (``all`` and each paper group) and metric: the paired effect against the run's own baseline
on the same papers (steer/results.accumulate_effects, the accumulator of the steer summaries) with its percentile
bootstrap interval over the papers (steer_effects.py), and per finished cell the condition ``<cell>:controls`` (the mean
over the cell's controls per paper, with its interval). Per real +v vector of a finished cell: its rank among the cell's
own controls (steer/results.own_controls and rank_among_controls, the rank of the steer summaries) and among the
controls of the same strength and position pooled over the finished cells of the same run whose layer is within
``pool_layers`` of it (the design: 25 controls once the 5 layers are finished), each with the p of a rank,
(rank + 1) / (controls + 1). Per finished cell, its controls' effects, so that a change with the layer can be seen
before the controls are pooled (steer_tables.py).

Several runs (user, 2026-10-22: the A100 run and the H200 run of the same vectors are read as one look, each against
its own baseline, no marking apart from the ``run`` column): a layer finished in two runs is refused (two effects at
one layer, no rule to choose), the runs must be of one model. Strength = the multiple of the natural norm when the run's
alphas are multiples (``alpha_multiples``: the k-th smallest alpha of a layer is the k-th smallest multiple); else the
alpha itself, the same at every layer.

Worked example: shard 1 has written the baseline, the 9 settings of cell (layer 0, x1) and 3 of cell (layer 0, x2);
shards 2-4 have written cell (layer 0, x1) too. Then cell (0, x1) is finished, its 4 vectors are ranked among its 5
controls (rank 0 of 5: p = 1/6) and pooled with no other layer yet (layers 1 and 2 come late in the order); the 3
settings of (0, x2) are counted as being written and left out."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ...common import runs
from ...common.config import ConfigError
from ...common.files import sha256_file
from ...common.shard_merge import ShardMergeError, check_identical, check_shards
from ...common.shards import shard_dir, take_shard
from ..split.results import load_split, papers_of, split_file
from ..steer.results import ANSWERS, BASELINE, GRID_FILE, METRICS, STAGE as STEER, accumulate_effects, iter_rows, load_grid
from .inputs import EntryResult
from .results import ALL, CONTROLS, SETTINGS, entry_file
from .steer_effects import PaperEffects, controls_conditions, members_of, with_intervals
from .steer_tables import cells_table, controls_table, finished_cells, ordered, settings_table

RUN_KEYS = ("run", "shards")          # one item of ``steer_runs``: the plain run reference and its number of shard folders


# ── the options and the shard folders ────────────────────────────────────────

def check_options(metrics, pool_layers) -> tuple[list[str], int]:
    """The E5 settings checked (ConfigError otherwise): ``metrics`` a non-empty list of the panel metrics a steer run
    in answers mode summarises (steer/results.METRICS), ``pool_layers`` a whole number >= 0."""
    if not isinstance(metrics, (list, tuple)) or not metrics or [m for m in metrics if m not in METRICS[ANSWERS]]:
        raise ConfigError(f"metrics must be a list of the panel metrics {', '.join(METRICS[ANSWERS])}; got {metrics!r}")
    if not _whole(pool_layers) or pool_layers < 0:
        raise ConfigError(f"pool_layers must be a whole number of layers (0 or more), got {pool_layers!r}")
    return list(metrics), pool_layers


def _whole(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def check_steer_runs(items) -> list[dict]:
    """``steer_runs`` checked (ConfigError otherwise): a non-empty list of ``{run: steer/<date>_<model>_<tag>, shards: N}``
    (RUN_KEYS, no other key; N a whole number >= 2), no run named twice. Returns the items as ``{run, shards}``."""
    if not isinstance(items, (list, tuple)) or not items:
        raise ConfigError(f"steer_runs must be a non-empty list of {{run, shards}} items, got {items!r}")
    out = []
    for item in items:
        if not isinstance(item, dict) or set(item) != set(RUN_KEYS):
            raise ConfigError(f"each item of steer_runs has the keys {RUN_KEYS} and no other, got {item!r}")
        if not isinstance(item["run"], str) or not item["run"]:
            raise ConfigError(f"steer_runs: run must be the plain reference of a steer run, got {item['run']!r}")
        if not _whole(item["shards"]) or item["shards"] < 2:
            raise ConfigError(f"steer_runs: shards must be the number of shard folders of {item['run']} (2 or more), got {item['shards']!r}")
        out.append({"run": item["run"], "shards": item["shards"]})
    refs = [i["run"] for i in out]
    if len(set(refs)) != len(refs):
        raise ConfigError(f"steer_runs names a run twice: {refs}")
    return out


def runs_named(steer_run: str | None, shards, steer_runs) -> tuple[list[dict] | None, None]:
    """The steer runs named one way (ConfigError with both, or with ``shards`` alone): ``steer_run`` with ``shards``
    (one run, the form before 2026-10-22) becomes the one-item list of ``steer_runs``; (None, None) without either."""
    if steer_run and steer_runs:
        raise ConfigError("name the steer runs one way: steer_run with shards (one run), or steer_runs (a list of {run, shards})")
    if steer_run:
        return [{"run": steer_run, "shards": shards}], None
    if shards is not None:
        raise ConfigError("shards belongs to steer_run (one run); with steer_runs each item names its own shards")
    return steer_runs, None


def open_runs(items: list[dict]) -> tuple[list[tuple[str, list[Path], list[dict]]], str]:
    """Per item of ``check_steer_runs`` its plain reference (written back into the item), its shard folders and their
    checked cards (check_shard_cards), and the runs' model (UpstreamError when they differ: the look is of one model)."""
    shards, models = [], []
    for item in items:
        dirs = shard_folders(item["run"], item["shards"])
        cards = check_shard_cards(dirs)
        item["run"] = runs.run_ref(runs.resolve_run(item["run"]))
        shards.append((item["run"], dirs, cards))
        models.append(str(cards[0].get("model") or "unknown-model"))
    if len({m.lower() for m in models}) > 1:
        raise runs.UpstreamError(f"the steer runs are of different models {models}: they cannot be read as one look")
    return shards, models[0]


def shard_folders(steer_run: str | Path, n: int) -> list[Path]:
    """The N shard folders of a steer run named by its plain reference (``steer/<date>_<model>_<tag>``)."""
    return [shard_dir(runs.resolve_run(steer_run), k, n) for k in range(1, n + 1)]


def check_shard_cards(dirs: list[Path]) -> list[dict]:
    """The run cards of the shards (common/shard_merge.check_shards without ``require_complete``: each started, is
    shard K of N, all with the settings of shard 1 but the shard), each a steer run in answers mode with its grid.json,
    all with the same grid.json (common/shard_merge.check_identical); UpstreamError (ShardMergeError for the grid)
    names the first that is not."""
    try:
        cards = check_shards(dirs, len(dirs), require_complete=False)
    except ShardMergeError as e:
        raise runs.UpstreamError(str(e)) from None
    for k, (d, card) in enumerate(zip(dirs, cards), 1):
        mode = (card.get("settings") or {}).get("mode")
        if not (d / GRID_FILE).exists():
            raise runs.UpstreamError(f"shard {k} of {len(dirs)} has not started (no {GRID_FILE} in {d})")
        if card.get("step") != STEER or mode != ANSWERS:
            raise runs.UpstreamError(f"{runs.run_ref(d)} is not a steer run in mode {ANSWERS!r} (step {card.get('step')!r}, mode {mode!r})")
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


# ── one run ──────────────────────────────────────────────────────────────────

def read_run(run: str, dirs: list[Path], cards: list[dict], metrics, n_boot: int, seed: int, papers: list[dict] | None = None):
    """One steer run (``run``: its plain reference) read: its settings table (steer_tables.settings_table, with the
    intervals and the ``<cell>:controls`` conditions), its finished cells, its ``partial`` record and the files read (its
    split, each shard's grid.json). Reads every shard's rows three times, as streams: the coverage, then the effects per
    group (the per-paper store filled on the way), then over all papers. UpstreamError: a baseline not finished in every shard."""
    settings = cards[0]["settings"]
    grid = load_grid(dirs[0])
    shares, groups, split = shard_papers(settings, len(dirs), papers)
    strength = strengths(grid, settings)
    coverage, baseline, counts = read_coverage(dirs, shares, metrics)
    finished = finished_settings(grid, coverage, shares)
    if BASELINE not in finished:
        raise runs.UpstreamError(f"{run}: the baseline is not finished in every shard yet: no effect can be computed")
    ids = [g["setting_id"] for g in grid]
    store = PaperEffects([s for s in ids if s in finished], [pid for share in shares for pid in share], baseline, metrics)
    stats = accumulate_effects(baseline, (store.record(rows) for rows in _finished_rows(dirs, finished)), metrics, groups)
    stats.update(accumulate_effects(baseline, _finished_rows(dirs, finished), metrics, {pid: ALL for pid in groups}))
    members = members_of(store, groups, sorted(set(groups.values())), ALL)
    cells = finished_cells(grid, finished)
    cell_strength = {(int(g["layer"]), float(g["alpha"]), g["position"]): strength[g["setting_id"]] for g in grid
                     if g["setting_id"] != BASELINE}
    conditions, fields = controls_conditions(store, grid, cells, members, n_boot, seed)
    strength.update({sid: cell_strength[(f["layer"], f["alpha"], f["position"])] for sid, f in fields.items()})   # the cell's
    stats = with_intervals(stats, store, members, n_boot, seed)
    for g, extra in conditions.items():
        stats[g] = pd.concat([stats[g], extra], ignore_index=True)
    table = settings_table(run, stats, grid, fields, strength, metrics)
    written = {sid for cov in coverage for sid in cov}
    by_group = {g: sum(v == g for v in groups.values()) for g in sorted(set(groups.values()))}
    partial = {"run": run, "shards": counts, "n_settings": len(ids), "n_finished": len(finished),
               "n_being_written": sum(1 for s in ids if s in written and s not in finished),
               "n_not_started": sum(1 for s in ids if s not in written), "n_cells": len(cell_strength), "n_cells_finished": len(cells),
               "finished_cells": [{"run": run, "layer": L, "strength": cell_strength[(L, a, p)], "position": p} for L, a, p in cells],
               "n_papers": len(groups), "n_papers_by_group": by_group, "split": settings.get("split_tag"),
               "checks": {"n_rows_read": sum(c["n_rows_read"] for c in counts), "n_repeated": sum(c["n_repeated"] for c in counts),
                          "n_baseline_papers": len(baseline)}}
    files = {f"split:{run}": split, **{f"grid:{run}:shard{k}": d / GRID_FILE for k, d in enumerate(dirs, 1)}}
    return table, cells, partial, files


# ── the entry ────────────────────────────────────────────────────────────────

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


def steer_partial(shards: list[tuple[str, list[Path], list[dict]]], metrics, pool_layers: int, n_boot: int, seed: int,
                  papers: list[dict] | None = None) -> tuple[EntryResult, dict, dict[str, Path]]:
    """E5 on the checked shard folders of one or several steer runs (``shards`` = per run its plain reference, its
    folders and their cards, check_shard_cards): the three tables, the ``partial`` record of run.json (per run under ``runs``: the shards read,
    the settings finished, being written and not started, the finished cells, the papers per group; the totals over the
    runs at the top, every finished cell with its run) and the files read. UpstreamError when a baseline is not finished
    in every shard, or a layer holds a finished cell in two runs. Settings outside a finished cell are left out."""
    tables, cells, partials, files = {}, {}, [], {}
    for run, dirs, cards in shards:
        table, finished, partial, read = read_run(run, dirs, cards, metrics, n_boot, seed, papers)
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
