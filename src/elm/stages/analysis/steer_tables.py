"""E5's three tables (steer_partial.py reads the rows and calls these; results.py names the columns): per steer run
the settings table (every finished setting per group and metric, with its interval and the ``<cell>:controls``
conditions of steer_effects.py), the cells table (per real +v vector of a finished cell its rank and p among the
cell's own controls and among the controls of the same strength and position pooled over the finished cells of the
SAME run whose layer is within ``pool_layers``: the runs are on different cards, each with its own baseline, so a pool
never crosses a run) and the controls table (per finished cell its controls' effects). Every row names its ``run``;
the rows of several runs are stacked and ordered by group, metric, then position, strength and layer, so the layers
of both runs read in order."""

from __future__ import annotations

import math

import pandas as pd

from ...authorship.metrics.panel import better_sign
from ..steer.results import BASELINE, CONTROL_KINDS, PLUS, RANDOM, own_controls, rank_among_controls
from ..vectors.results import REAL, SHUFFLED
from .results import ALL, COLUMNS, E5_CONTROL_COLUMNS, E5_SETTING_COLUMNS
from .steer_effects import INTERVAL_COLUMNS


RANK_COLUMNS = ("rank_in_cell", "rank_pooled")   # the ranks of the cells table, nullable integers


def rank_p(rank: float, n_controls: int) -> float:
    """The p of a rank among controls: (rank + 1) / (controls + 1), so 1 / (m + 1) when the vector beats all m of
    them (5 controls: 1/6; 25: 1/26); NaN without a rank or without controls."""
    return math.nan if n_controls == 0 or math.isnan(rank) else (rank + 1) / (n_controls + 1)


def ordered(t: pd.DataFrame, metrics, by) -> pd.DataFrame:
    """Rows by group (``all`` first, then the groups by name), metric (as asked), then ``by``; stable."""
    groups = [ALL, *sorted(g for g in set(t["group"]) if g != ALL)]
    key = {"group": groups.index, "metric": list(metrics).index}
    return t.sort_values(["group", "metric", *by], key=lambda c: c.map(key[c.name]) if c.name in key else c,
                         kind="stable").reset_index(drop=True)


def settings_table(run: str, stats: dict[str, pd.DataFrame], grid: list[dict], conditions: dict[str, dict],
                   strength: dict[str, float], metrics) -> pd.DataFrame:
    """E5_SETTING_COLUMNS of one run: every finished setting (the baseline first, then the run's order, then the
    ``<cell>:controls`` conditions, ``conditions`` = their fields) per group and metric, with INTERVAL_COLUMNS."""
    fields = {**{g["setting_id"]: g for g in grid}, **conditions}
    order = {sid: i for i, sid in enumerate(fields)}
    rows = [{**fields[r["setting_id"]], "run": run, "group": group, "metric": r["metric"], "strength": strength.get(r["setting_id"], math.nan),
             "n": int(r["n"]), "mean": r["mean"], "effect": r["effect"], **{c: r[c] for c in INTERVAL_COLUMNS},
             "_order": order[r["setting_id"]]}
            for group, s in stats.items() for r in s.to_dict("records") if r["setting_id"] in fields]
    if not rows:
        return pd.DataFrame(columns=list(E5_SETTING_COLUMNS))
    return ordered(pd.DataFrame(rows), metrics, ["_order"])[list(E5_SETTING_COLUMNS)]


def finished_cells(grid: list[dict], finished: set[str]) -> list[tuple[int, float, str]]:
    """The (layer, alpha, position) cells whose every setting is finished, in the run's order."""
    cells: dict[tuple, list[str]] = {}
    for s in grid:
        if s["setting_id"] != BASELINE:
            cells.setdefault((int(s["layer"]), float(s["alpha"]), s["position"]), []).append(s["setting_id"])
    return [c for c, ids in cells.items() if all(i in finished for i in ids)]


def in_cells(settings: pd.DataFrame, cells: dict[str, list[tuple]]) -> pd.DataFrame:
    """The rows of ``settings`` (several runs) whose (layer, alpha, position) is a finished cell of their run
    (``cells`` = {run: its finished cells})."""
    keys = {(run, *c) for run, cs in cells.items() for c in cs}
    keep = [(r, int(L), float(a), p) in keys for r, L, a, p in zip(settings["run"], settings["layer"], settings["alpha"], settings["position"])]
    return settings[keep]


def cells_table(settings: pd.DataFrame, cells: dict[str, list[tuple]], pool_layers: int, metrics) -> pd.DataFrame:
    """COLUMNS["E5"]: per real +v vector of a finished cell, group and metric, its effect with its interval, its rank
    and p among the cell's own controls, and among its own controls of the same strength and position in the finished
    cells of the same run whose layer is within ``pool_layers`` of it (its own cell included; ``pooled_layers`` names
    them)."""
    rows = []
    for (run, group, metric, strength, position), part in in_cells(settings, cells).groupby(
            ["run", "group", "metric", "strength", "position"], sort=False):
        real = part[(part["kind"] == REAL) & (pd.to_numeric(part["sign"], errors="coerce") == PLUS)]
        for r in real.to_dict("records"):
            own = own_controls(part, r["method"])
            cell = part.loc[own & (part["layer"] == r["layer"]), "effect"]
            near = part[own & ((part["layer"] - r["layer"]).abs() <= pool_layers)]
            sign = better_sign(metric)
            rank_c, rank_n = rank_among_controls(r["effect"], cell.tolist(), sign), rank_among_controls(r["effect"], near["effect"].tolist(), sign)
            n_c, n_n = int(cell.notna().sum()), int(near["effect"].notna().sum())
            rows.append({**{k: r[k] for k in ("run", "group", "metric", "position", "strength", "layer", "alpha", "setting_id", "method",
                                              "aggregation", "n", "effect", *INTERVAL_COLUMNS)},
                         "rank_in_cell": rank_c, "n_controls_in_cell": n_c, "p_cell": rank_p(rank_c, n_c),
                         "rank_pooled": rank_n, "n_controls_pooled": n_n, "pooled_layers": ";".join(str(L) for L in sorted(set(near["layer"]))),
                         "p_pooled": rank_p(rank_n, n_n)})
    if not rows:
        return pd.DataFrame(columns=list(COLUMNS["E5"]))
    t = pd.DataFrame(rows)
    for c in RANK_COLUMNS:                          # counts, empty for n_names (sign 0): nullable integers, never "5.0"
        t[c] = t[c].astype("Int64")
    return ordered(t, metrics, ["position", "strength", "layer"])[list(COLUMNS["E5"])]


def controls_table(settings: pd.DataFrame, cells: dict[str, list[tuple]], metrics) -> pd.DataFrame:
    """E5_CONTROL_COLUMNS: per finished cell, group and metric, the effects of its controls (random directions and
    label-shuffled vectors; NaN effects left out): their number, mean, sd, smallest, largest, and the mean of each kind."""
    rows = []
    for (run, group, metric, strength, position, layer), part in in_cells(settings, cells).groupby(
            ["run", "group", "metric", "strength", "position", "layer"], sort=False):
        e = part.loc[part["kind"].isin(CONTROL_KINDS), "effect"].dropna()
        rnd, shf = (part.loc[part["kind"] == k, "effect"].dropna() for k in (RANDOM, SHUFFLED))
        rows.append({"run": run, "group": group, "metric": metric, "position": position, "strength": strength, "layer": layer,
                     "alpha": part["alpha"].iat[0], "n_controls": len(e), "control_mean": e.mean() if len(e) else math.nan,
                     "control_sd": e.std(ddof=1) if len(e) > 1 else math.nan, "control_min": e.min() if len(e) else math.nan,
                     "control_max": e.max() if len(e) else math.nan, "random_mean": rnd.mean() if len(rnd) else math.nan,
                     "shuffled_mean": shf.mean() if len(shf) else math.nan})
    if not rows:
        return pd.DataFrame(columns=list(E5_CONTROL_COLUMNS))
    return ordered(pd.DataFrame(rows), metrics, ["position", "strength", "layer"])[list(E5_CONTROL_COLUMNS)]
