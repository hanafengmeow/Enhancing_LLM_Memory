"""E5's per-paper effects (steer_partial.py reads the rows, steer_tables.py writes the tables): for every finished
setting of ONE steer run and every metric, each paper's value and its paired effect against the run's own baseline,
held in memory (``PaperEffects``: one float64 array [setting, paper] per metric; a full run, 3,456 settings x 1,833
papers x 4 metrics, is about 200 MB; chosen over a stream per setting because a run's rows arrive shard by shard, each
shard in its own setting order, so the settings are complete only once every shard is read). From them:

- the percentile bootstrap interval of every mean effect (``with_intervals``: evaluate/stats.bootstrap_ci through
  evaluate/results, the one bootstrap of the project, resampling the papers with replacement, ``blocks=None``: the 566 known tune papers of
  split v3 fall in 564 author blocks, so papers are the unit here, and a look at test-part papers is refused,
  steer_runs.open_runs; base.yaml analysis.n_bootstrap, bootstrap_seed and ci_level, ``Bootstrap``);
- the condition ``<cell>:controls`` of every finished cell (``controls_conditions``: per paper the mean over the
  cell's controls, its random directions and its label-shuffled vectors, of their value, evaluate/results.controls_mean;
  the evaluate stage's ``<setting id>:controls`` takes only the shuffled vectors of the setting's own method, so a cell
  whose shuffled vectors come from more than one method is refused here, a per-cell condition could not follow that
  rule; its effect against the baseline, with the same interval).

Worked example (test_steer_partial.py): at layer 1, strength 1 the controls' effects on m are 0.10, 0.20 and 0.30 on
every paper, so ``L1-a0.02-p1gen:controls`` has 0.20 per paper and the interval [0.20, 0.20]; a setting whose effect is
0 on every paper has [0, 0]."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import pandas as pd

from ...common.files import float_or_nan
from ..evaluate.results import CONTROLS, CONTROLS_SUFFIX, bootstrap_ci, controls_mean
from ...common.runs import UpstreamError
from ..steer.results import BASELINE, CONTROL_KINDS, SHUFFLED, STATS_COLUMNS, cell_name



class Bootstrap(NamedTuple):
    """E5's interval settings, from base.yaml analysis (n_bootstrap, bootstrap_seed, ci_level), recorded in run.json."""
    n: int
    seed: int
    level: float

INTERVAL_COLUMNS = ("ci_low", "ci_high")
NONE = "none"               # the method, aggregation and position of a condition that is no vector (as the baseline's in grid.json)


class PaperEffects:
    """The values of ``metrics`` of every paper of ``papers`` under every setting of ``settings`` (float64 arrays
    [setting, paper], NaN until a row is recorded), the baseline's values per paper (the first row per paper of
    ``baseline``), and the paired effects. ``record`` passes a shard's rows through and keeps the first row of every
    (paper, setting) (as steer/results.accumulate_effects counts them); a metric the row lacks or holds as null is NaN."""

    def __init__(self, settings: list[str], papers: list[str], baseline: list[dict], metrics) -> None:
        self.metrics = list(metrics)
        self.setting_index = {sid: i for i, sid in enumerate(settings)}
        self.paper_index = {pid: j for j, pid in enumerate(papers)}
        self.papers = list(papers)
        self.values = {m: np.full((len(settings), len(papers)), math.nan) for m in self.metrics}
        self.filled = np.zeros((len(settings), len(papers)), dtype=bool)
        self.base = {m: np.full(len(papers), math.nan) for m in self.metrics}
        seen: set[str] = set()
        for r in baseline:
            j = self.paper_index.get(r["paper_id"])
            if j is not None and r["paper_id"] not in seen:
                seen.add(r["paper_id"])
                for m in self.metrics:
                    self.base[m][j] = float_or_nan(r.get(m))

    def record(self, rows):
        """The rows, unchanged, with each (paper, setting) of the store recorded once (its first row)."""
        for r in rows:
            i, j = self.setting_index.get(r["setting_id"]), self.paper_index.get(r["paper_id"])
            if i is not None and j is not None and not self.filled[i, j]:
                self.filled[i, j] = True
                for m in self.metrics:
                    self.values[m][i, j] = float_or_nan(r.get(m))
            yield r

    def effects(self, setting_id: str, metric: str, members: np.ndarray) -> np.ndarray:
        """The paired effects of ``members`` (paper indexes) under the setting: value minus the baseline's value
        (NaN when either is); 0 for the baseline itself where it has a value."""
        i = self.setting_index[setting_id]
        v = self.values[metric][i, members]
        return np.where(np.isnan(v), math.nan, 0.0) if setting_id == BASELINE else v - self.base[metric][members]


def members_of(store: PaperEffects, group_of: dict[str, str], groups: list[str], every: str) -> dict[str, np.ndarray]:
    """``{group: the paper indexes of the group}`` for ``groups`` and ``every`` (every paper of the store)."""
    out = {every: np.arange(len(store.papers))}
    for g in groups:
        out[g] = np.array([j for j, pid in enumerate(store.papers) if group_of.get(pid) == g], dtype=int)
    return out


def interval(d: np.ndarray, boot: Bootstrap) -> tuple[float, float]:
    """The two-sided ``boot.level`` percentile bootstrap interval of the mean of ``d`` over ``boot.n`` resamples of its
    papers (NaN left out; NaN, NaN without any), evaluate/stats.bootstrap_ci with ``blocks=None`` (module docstring)."""
    return bootstrap_ci(d, boot.n, boot.seed, boot.level, blocks=None)


def with_intervals(stats: dict[str, pd.DataFrame], store: PaperEffects, members: dict[str, np.ndarray],
                   boot: Bootstrap) -> dict[str, pd.DataFrame]:
    """``stats`` (steer/results.accumulate_effects: {group: setting_id, metric, n, mean, effect}) with INTERVAL_COLUMNS
    added to every row from the store's per-paper effects of that group (the baseline's rows: [0, 0] over its papers)."""
    out = {}
    for g, table in stats.items():
        ci = [interval(store.effects(r["setting_id"], r["metric"], members[g]), boot) for r in table.to_dict("records")]
        out[g] = table.assign(ci_low=[lo for lo, _ in ci], ci_high=[hi for _, hi in ci])
    return out


def controls_conditions(store: PaperEffects, grid: list[dict], cells, members: dict[str, np.ndarray],
                        boot: Bootstrap) -> tuple[dict[str, pd.DataFrame], dict[str, dict]]:
    """Per finished cell of ``cells`` ((layer, alpha, position), steer_tables.finished_cells) the condition
    ``<cell name>:controls``: per paper the mean over the cell's controls (CONTROL_KINDS settings of the grid in the
    cell) of their value of every metric (controls_mean), its effect against the baseline, per group and metric the
    papers with a value, their mean, the mean effect and its interval. Returns ({group: STATS_COLUMNS +
    INTERVAL_COLUMNS}, {condition id: its fields as a grid entry: kind CONTROLS, method and aggregation NONE, seed 0,
    the cell's layer, alpha and position, sign NaN}). A cell without a control in the grid gets no condition;
    UpstreamError when a finished cell's shuffled vectors come from more than one method (module docstring)."""
    by_cell: dict[tuple, list[str]] = {}
    shuffled_methods: dict[tuple, set] = {}
    for s in grid:
        if s["setting_id"] != BASELINE and s["kind"] in CONTROL_KINDS:
            key = (int(s["layer"]), float(s["alpha"]), s["position"])
            by_cell.setdefault(key, []).append(s["setting_id"])
            if s["kind"] == SHUFFLED:
                shuffled_methods.setdefault(key, set()).add(s["method"])
    rows: dict[str, list[dict]] = {}
    fields = {}
    n_papers = len(store.papers)
    for layer, alpha, position in cells:
        ids = by_cell.get((layer, alpha, position))
        if not ids:
            continue
        if len(shuffled_methods.get((layer, alpha, position), ())) > 1:
            raise UpstreamError(f"cell {cell_name(layer, alpha, position)} holds label-shuffled vectors of the methods "
                                f"{sorted(shuffled_methods[(layer, alpha, position)])}: its controls condition would mix them, "
                                "while each setting is judged against the shuffled vectors of its own method")
        sid = f"{cell_name(layer, alpha, position)}{CONTROLS_SUFFIX}"
        fields[sid] = {"setting_id": sid, "kind": CONTROLS, "method": NONE, "aggregation": NONE, "seed": 0, "layer": layer,
                       "alpha": alpha, "position": position, "sign": math.nan}
        idx = [store.setting_index[c] for c in ids]
        long = pd.DataFrame({m: store.values[m][idx, :].reshape(-1) for m in store.metrics})
        per_paper = controls_mean(long, np.tile(np.arange(n_papers), len(ids))).reindex(range(n_papers))   # by paper position
        for g, mem in members.items():
            for m in store.metrics:
                v = per_paper[m].to_numpy()[mem]
                d = v - store.base[m][mem]
                lo, hi = interval(d, boot)
                rows.setdefault(g, []).append({"setting_id": sid, "metric": m, "n": int(np.sum(~np.isnan(d))),
                                               "mean": float(np.nanmean(v)) if np.any(~np.isnan(v)) else math.nan,
                                               "effect": float(np.nanmean(d)) if np.any(~np.isnan(d)) else math.nan,
                                               "ci_low": lo, "ci_high": hi})
    columns = [*STATS_COLUMNS, *INTERVAL_COLUMNS]
    return {g: pd.DataFrame(r, columns=columns) for g, r in rows.items()}, fields
