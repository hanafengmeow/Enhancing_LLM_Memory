"""The figures of an analysis run, drawn from its own tables (never from an in-memory table, so ``scripts/figures.py
<run>`` draws the same ones again). An E5 run (e5.csv present): the layer curves (results.LAYER_CURVES: m, hr2 when the
look measured it, and info on the known papers, m on the recalled papers), one PNG each (results.layer_curves_name) from
e5_settings.csv: one panel per strength of the runs read, x = every layer in the table in order (categorical ticks: the
finished layers are not evenly spaced), y = the effect x 100 (extra true authors named per 100 papers of the group; for
info, per 100 true authors; for hr2, its change x 100), one line per real aggregation (mean, median, wmean, pca) with
its interval as error bars, each aggregation shifted sideways within its layer so every error bar shows; the cell's
``<cell>:controls`` condition (the controls' mean) as a dashed line without error bars, the cell's single controls
(random and shuffled) as a grey band from the lowest to the highest effect; a line at 0, one y axis for all panels, the
legend under the panels; no title (the caption or the slide names the runs, the papers and the baseline). The canvas
is drawn at the width it is shown on a slide (SHOWN_WIDTH), so every text keeps its size there (rules/figures.md). A
run with another entry, or none, gets no figure ([]). figures/README.md records the commit that drew them
(common/plots.stamp). Written by report.write_steer_partial_run after the tables."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from ...common import plots
from ..evaluate.results import CONTROLS
from ..steer.results import CONTROL_KINDS, PLUS
from ..vectors.results import REAL
from .results import LAYER_CURVES, SETTINGS, entry_file, layer_curves_name, load_entry

# One colour (ColorBrewer Dark2, common/plots.PALETTES) and marker per aggregation, the same in every figure; an
# aggregation not here gets matplotlib's next colour.
AGGREGATIONS = dict(zip(("mean", "median", "wmean", "pca"), zip(plots.PALETTES["qualitative"], ("o", "s", "D", "^"))))
CONTROL_STYLE = {"color": plots.CONTROL_GREY, "linestyle": "--", "linewidth": 1.3}
SCALE = 100
AXIS_LABELS = {"m": "extra true authors named\nper 100 {group} papers", "info": "extra true authors per 100\ntrue authors (Info x 100), {group} papers",
               "hr2": "change in HR2 x 100,\n{group} papers (lower = better)"}
SHOWN_WIDTH = 9.4               # inches: a 10 in wide slide less 0.3 in margins (the figure pages of the deck of 2026-10-26); the canvas is drawn at that size
FONT = {"title": 12, "label": 11, "tick": 11, "legend": 11}   # so every text is >= 11 pt where it is shown (rules/figures.md)
AGG_OFFSET = 0.13               # the aggregations of a layer are drawn this far apart (in layers), so every error bar shows
PANEL_COLUMNS = 3
PANEL_WIDTH, PANEL_HEIGHT = SHOWN_WIDTH / PANEL_COLUMNS, 1.95
LEGEND_HEIGHT = 0.35             # inches under the panels for the legend


def _rows(settings: pd.DataFrame, group: str, metric: str) -> pd.DataFrame:
    """The real +v vectors and the ``:controls`` conditions of one group and metric, with a strength."""
    t = settings[(settings["group"] == group) & (settings["metric"] == metric) & settings["strength"].notna()]
    real = (t["kind"] == REAL) & (pd.to_numeric(t["sign"], errors="coerce") == PLUS)
    return t[real | (t["kind"] == CONTROLS)]


def _errorbar(ax, x, rows: pd.DataFrame, label: str, **style) -> None:
    y = rows["effect"].to_numpy() * SCALE
    err = np.vstack([((rows["effect"] - rows["ci_low"]).clip(lower=0) * SCALE).to_numpy(),
                     ((rows["ci_high"] - rows["effect"]).clip(lower=0) * SCALE).to_numpy()])     # [2, n]: below and above
    ax.errorbar(x, y, yerr=err, capsize=0, elinewidth=0.8, markersize=4.5, linewidth=1.4, label=label, **style)


def plot_layer_curves(settings: pd.DataFrame, metric: str, group: str, path: str | Path) -> bool:
    """One PNG (module docstring) of ``metric`` on ``group`` from e5_settings.csv (``settings``, one or several runs).
    False, nothing drawn, when the group has no real vector in the table."""
    if metric not in set(settings["metric"]):
        return False
    rows = _rows(settings, group, metric)
    if rows.empty or not (rows["kind"] == REAL).any():
        return False
    strengths = sorted(rows["strength"].unique())
    layers = sorted(int(L) for L in rows["layer"].unique())
    x_of = {L: i for i, L in enumerate(layers)}
    n_cols = min(PANEL_COLUMNS, len(strengths))
    n_rows = math.ceil(len(strengths) / n_cols)
    fig = plots.figure(PANEL_WIDTH * PANEL_COLUMNS, PANEL_HEIGHT * n_rows + LEGEND_HEIGHT)
    axes = fig.subplots(n_rows, n_cols, sharey=True, sharex=True, squeeze=False)
    xs = np.arange(len(layers))
    for ax, strength in zip(axes.flat, strengths):
        part = rows[rows["strength"] == strength]
        single = settings[(settings["group"] == group) & (settings["metric"] == metric) & settings["kind"].isin(CONTROL_KINDS)
                          & (settings["strength"] == strength)]
        band = single.groupby("layer")["effect"].agg(["min", "max"]).reindex(layers) * SCALE
        if band["min"].notna().any():          # every single control of the cell, min to max: what "above all controls" means
            ax.fill_between(xs, band["min"], band["max"], color=plots.CONTROL_BAND, alpha=0.9, lw=0, label="single controls (min-max)")
        c = part[part["kind"] == CONTROLS].set_index("layer")["effect"].reindex(layers) * SCALE
        if c.notna().any():
            ax.plot(xs, c.to_numpy(), label="controls' mean", **CONTROL_STYLE)
        aggs = [*AGGREGATIONS, *sorted(set(part.loc[part["kind"] == REAL, "aggregation"]) - set(AGGREGATIONS))]
        for k, agg in enumerate(aggs):
            r = part[(part["kind"] == REAL) & (part["aggregation"] == agg)].sort_values("layer")
            if len(r):
                color, marker = AGGREGATIONS.get(agg, (None, "o"))
                x = [x_of[int(L)] + (k - (len(aggs) - 1) / 2) * AGG_OFFSET for L in r["layer"]]   # side by side within a layer
                _errorbar(ax, x, r, agg, color=color, marker=marker)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(xs, [str(L) for L in layers], fontsize=FONT["tick"], rotation=90)
        ax.tick_params(axis="y", labelsize=FONT["tick"])
        ax.set_title(f"strength {strength:g}x natural norm", fontsize=FONT["title"])
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes.flat[len(strengths):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("layer", fontsize=FONT["label"])
    for ax in axes[:-1].flat:
        ax.tick_params(axis="x", labelbottom=False)     # the layers are named once, under the last row
    fig.supylabel(AXIS_LABELS.get(metric, f"effect on {metric} x {SCALE}, {{group}} papers").format(group=group), fontsize=FONT["label"])
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=FONT["legend"], frameon=False,
               handlelength=1.5, columnspacing=1.0)    # under the panels: it covers no data
    fig.tight_layout(rect=(0, LEGEND_HEIGHT / (PANEL_HEIGHT * n_rows + LEGEND_HEIGHT), 1, 1), h_pad=0.4, w_pad=0.3)
    plots.save(fig, path)
    return True


def write_figures(run_dir: str | Path) -> list[str]:
    """The LAYER_CURVES of an E5 run (e5.csv and e5_settings.csv present) into figures/, and figures/README.md; returns
    the files written, relative to the run folder; [] for a run without E5. A settings table without the intervals (a
    look written before 2026-10-22) is refused: the figure needs them."""
    run_dir = Path(run_dir)
    if not (run_dir / entry_file("E5")).exists():
        return []
    settings = load_entry(run_dir, "E5", SETTINGS)
    if settings is None:
        raise FileNotFoundError(f"{run_dir} holds {entry_file('E5')} but not {entry_file('E5', SETTINGS)}: the layer curves read the latter")
    missing = [c for c in ("run", "ci_low", "ci_high") if c not in settings.columns]
    if missing:
        raise ValueError(f"{run_dir / entry_file('E5', SETTINGS)} lacks {missing}: a look written before the intervals (2026-10-22); "
                         "make a new look of the steer run instead of redrawing this one")
    out = []
    for metric, group in LAYER_CURVES:
        name = layer_curves_name(metric, group)
        if plot_layer_curves(settings, metric, group, run_dir / plots.FIGURES_DIR / name):
            out.append(f"{plots.FIGURES_DIR}/{name}")
    if out:
        plots.stamp(run_dir, out, f"The effect of every real vector by layer, one panel per strength, with the bootstrap intervals of "
                                  f"`{entry_file('E5', SETTINGS)}` as error bars and the cell's controls' mean as a dashed line.")
    return out
