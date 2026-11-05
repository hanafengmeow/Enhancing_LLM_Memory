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
(common/plots.stamp). Written by report.write_steer_partial_run after the tables.

An E7 run (e7.csv, e7_recall.csv; results.E7_FIGURES): (1) the cosine of every citation bin's mean difference with the
other build papers' mean by layer, the bins on a sequential scale (light = few citations), and the same for the groups,
each panel with the random-subset null (the lowest 2.5% to the highest 97.5% quantile over its subsets) as a grey band;
(2) the cosine of the true-minus-invented direction with the CAA mean vector by layer, one panel per read position, for
every probed name and for the names at list position 2+, with the shuffled-label null of each as a band and dotted lines.
Written by report.write_run after the tables."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from ...common import plots
from ..evaluate.results import CONTROLS
from ..steer.results import CONTROL_KINDS, PLUS
from ..vectors.results import REAL
from .results import E7_FIGURES, LAYER_CURVES, RECALL, SETTINGS, entry_file, layer_curves_name, load_entry

# One colour (ColorBrewer Dark2, common/plots.PALETTES) and marker per aggregation, the same in every figure; an
# aggregation not here gets matplotlib's next colour.
AGGREGATIONS = dict(zip(("mean", "median", "wmean", "pca"), zip(plots.PALETTES["qualitative"], ("o", "s", "D", "^"))))
CONTROL_STYLE = {"color": plots.CONTROL_GREY, "linestyle": "--", "linewidth": 1.3}
SCALE = 100
AXIS_LABELS = {"m": "extra true authors named\nper 100 {group} papers", "info": "extra true authors per 100\ntrue authors (Info x 100), {group} papers",
               "hr2": "change in HR2 x 100,\n{group} papers (lower = better)"}
SHOWN_WIDTH = plots.SLIDE_WIDTH  # the canvas is drawn at the width it is shown on a slide
FONT = {"title": 12, "label": plots.MIN_FONT_PT, "tick": plots.MIN_FONT_PT, "legend": plots.MIN_FONT_PT}   # every text >= 11 pt where shown
AGG_OFFSET = 0.13               # the aggregations of a layer are drawn this far apart (in layers), so every error bar shows
PANEL_COLUMNS = 3
PANEL_WIDTH, PANEL_HEIGHT = SHOWN_WIDTH / PANEL_COLUMNS, 1.95
LEGEND_HEIGHT = 0.35             # inches under the panels for the legend
# E7: the groups' colours and markers (qualitative), the bins on the sequential scale (its lightest class left out: a fill only)
GROUP_STYLE = dict(zip(("known", "notsure", "recalled"), zip(plots.PALETTES["qualitative"], ("o", "s", "D"))))
SUBSET_STYLE = {"all": (plots.PALETTES["qualitative"][0], "o", "every true and invented name"),
                "pos2plus": (plots.PALETTES["qualitative"][1], "s", "names at list position 2 or later")}
READ_AT_TITLES = {"before": "token before the name", "first": "name's first token", "last": "name's last token"}
MARK_EVERY = 4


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


def _bin_colours(bins: list[str]) -> list:
    """One colour per bin on the sequential scale, light = few citations, the lightest class skipped (a fill only)."""
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("bins", plots.PALETTES["sequential"][1:])
    return [cmap(t) for t in np.linspace(0, 1, max(len(bins), 2))]


def _null_band(ax, rows: pd.DataFrame, label: str) -> None:
    """The null's envelope over the panel's subsets: the lowest 2.5% to the highest 97.5% quantile per layer."""
    band = rows.groupby("layer")[["null_low", "null_high"]].agg({"null_low": "min", "null_high": "max"})
    if band["null_low"].notna().any():
        ax.fill_between(band.index, band["null_low"], band["null_high"], color=plots.CONTROL_BAND, alpha=0.9, lw=0, label=label or "_nolegend_")


def _finish_cosine_axis(ax, title: str) -> None:
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(title, fontsize=FONT["title"])
    ax.set_xlabel("layer", fontsize=FONT["label"])
    ax.tick_params(labelsize=FONT["tick"])
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)


def plot_bin_cosines(table: pd.DataFrame, path: str | Path) -> bool:
    """One PNG from e7.csv: left the citation bins, right the groups, each line a subset's cosine_leave_out by layer, the
    grey band the random-subset null over the panel's subsets. False when the table holds no bin and no group."""
    bins = table[table["subset_kind"] == "bin"]
    groups = table[table["subset_kind"] == "group"]
    if bins.empty and groups.empty:
        return False
    legend_height = 3.5 * LEGEND_HEIGHT                                  # up to 17 entries in 6 columns: 3 rows and a title
    fig = plots.figure(SHOWN_WIDTH, 3.4 + legend_height)
    axes = fig.subplots(1, 2, sharey=True)
    names = list(dict.fromkeys(bins["subset"]))                      # the table's order: base.yaml's bin order
    for name, colour in zip(names, _bin_colours(names)):
        r = bins[bins["subset"] == name].sort_values("layer")
        axes[0].plot(r["layer"], r["cosine_leave_out"], color=colour, linewidth=1.3, label=name)
    _null_band(axes[0], bins, "random subsets of the subset's size (2.5-97.5%)")
    _finish_cosine_axis(axes[0], "citation bins")
    for name in dict.fromkeys(groups["subset"]):
        r = groups[groups["subset"] == name].sort_values("layer")
        colour, marker = GROUP_STYLE.get(name, (None, "o"))
        axes[1].plot(r["layer"], r["cosine_leave_out"], color=colour, marker=marker, markevery=MARK_EVERY, markersize=4.5, linewidth=1.4, label=name)
    _null_band(axes[1], groups, None)                                   # the same null, named once in the legend
    _finish_cosine_axis(axes[1], "groups")
    axes[0].set_ylabel("cosine with the other\nbuild papers' mean", fontsize=FONT["label"])
    handles, labels = [], []
    for ax in axes:
        h, l = ax.get_legend_handles_labels()
        handles += h
        labels += l
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=FONT["legend"], frameon=False, handlelength=1.5, columnspacing=0.8,
               title="citation bins (light = few citations), groups, and the null", title_fontsize=FONT["legend"])
    fig.tight_layout(rect=(0, legend_height / (3.4 + legend_height), 1, 1), w_pad=0.5)
    plots.save(fig, path)
    return True


def plot_recall_cosines(table: pd.DataFrame, path: str | Path, vector: str = "mean") -> bool:
    """One PNG from e7_recall.csv: one panel per read position, the cosine of the true-minus-invented direction with the
    ``vector`` by layer, one line per subset of names with its shuffled-label null (a band for the first subset, dotted
    lines for the others). False when the table has no row of that vector."""
    rows = table[table["vector"] == vector]
    if rows.empty:
        return False
    positions = [p for p in READ_AT_TITLES if p in set(rows["read_at"])] or sorted(set(rows["read_at"]))
    legend_height = 2 * LEGEND_HEIGHT                                    # 4 entries in 2 columns
    fig = plots.figure(SHOWN_WIDTH, 2.9 + legend_height)
    axes = fig.subplots(1, len(positions), sharey=True, squeeze=False)[0]
    for ax, pos in zip(axes, positions):
        part = rows[rows["read_at"] == pos]
        for k, subset in enumerate(dict.fromkeys(part["subset"])):
            r = part[part["subset"] == subset].sort_values("layer")
            colour, marker, label = SUBSET_STYLE.get(subset, (None, "o", subset))
            if k == 0:
                ax.fill_between(r["layer"], r["null_low"], r["null_high"], color=plots.CONTROL_BAND, alpha=0.9, lw=0,
                                label=f"shuffled labels (2.5-97.5%), {label}")
            else:
                for q, lab in (("null_low", f"shuffled labels (2.5-97.5%), {label}"), ("null_high", None)):
                    ax.plot(r["layer"], r[q], color=plots.CONTROL_GREY, linestyle=":", linewidth=1.0, label=lab)
            ax.plot(r["layer"], r["cosine"], color=colour, marker=marker, markevery=MARK_EVERY, markersize=4.5, linewidth=1.4, label=label)
        _finish_cosine_axis(ax, READ_AT_TITLES.get(pos, pos))
    axes[0].set_ylabel(f"cosine with the\nCAA {vector} vector", fontsize=FONT["label"])
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(l) for l in sorted(labels, key=lambda l: l.startswith("shuffled"))]   # the lines first, their nulls under them
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower center", ncol=2, fontsize=FONT["legend"], frameon=False,
               handlelength=1.5, columnspacing=1.0)
    fig.tight_layout(rect=(0, legend_height / (2.9 + legend_height), 1, 1), w_pad=0.4)
    plots.save(fig, path)
    return True


def write_figures(run_dir: str | Path) -> list[str]:
    """The LAYER_CURVES of an E5 run (e5.csv and e5_settings.csv present) and the E7_FIGURES of an E7 run (e7.csv,
    e7_recall.csv) into figures/, and figures/README.md; returns the files written, relative to the run folder; [] for a
    run with neither. An E5 settings table without the intervals (a look written before 2026-10-22) is refused: the
    figure needs them."""
    run_dir = Path(run_dir)
    out, what = [], []
    if (run_dir / entry_file("E5")).exists():
        settings = load_entry(run_dir, "E5", SETTINGS)
        if settings is None:
            raise FileNotFoundError(f"{run_dir} holds {entry_file('E5')} but not {entry_file('E5', SETTINGS)}: the layer curves read the latter")
        missing = [c for c in ("run", "ci_low", "ci_high") if c not in settings.columns]
        if missing:
            raise ValueError(f"{run_dir / entry_file('E5', SETTINGS)} lacks {missing}: a look written before the intervals (2026-10-22); "
                             "make a new look of the steer run instead of redrawing this one")
        for metric, group in LAYER_CURVES:
            name = layer_curves_name(metric, group)
            if plot_layer_curves(settings, metric, group, run_dir / plots.FIGURES_DIR / name):
                out.append(f"{plots.FIGURES_DIR}/{name}")
        what.append(f"The effect of every real vector by layer, one panel per strength, with the bootstrap intervals of "
                    f"`{entry_file('E5', SETTINGS)}` as error bars and the cell's controls' mean as a dashed line.")
    bins, recall = load_entry(run_dir, "E7"), load_entry(run_dir, "E7", RECALL)
    if bins is not None and plot_bin_cosines(bins, run_dir / plots.FIGURES_DIR / E7_FIGURES["bins"]):
        out.append(f"{plots.FIGURES_DIR}/{E7_FIGURES['bins']}")
        what.append(f"`{E7_FIGURES['bins']}`: each citation bin's (left) and group's (right) mean difference against the other build "
                    f"papers' mean, cosine by layer (`{entry_file('E7')}` cosine_leave_out), the grey band the random-subset null.")
    if recall is not None and plot_recall_cosines(recall, run_dir / plots.FIGURES_DIR / E7_FIGURES["recall"]):
        out.append(f"{plots.FIGURES_DIR}/{E7_FIGURES['recall']}")
        what.append(f"`{E7_FIGURES['recall']}`: the true-minus-invented direction of the E6 states against the CAA mean vector, cosine by "
                    f"layer and read position (`{entry_file('E7', RECALL)}`), the shuffled-label null as a band (every name) and dotted lines (position 2+).")
    if out:
        plots.stamp(run_dir, out, " ".join(what))
    return out
