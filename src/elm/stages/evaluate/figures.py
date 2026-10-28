"""The figures of an evaluate run, drawn from its own bin_intervals.csv (never from an in-memory table, so
``scripts/figures.py <run>`` draws the same ones again): for every real +v setting of every steer run the curve over
citation bins with error bars of M and Info on the known papers and of M on the recalled papers, the setting against
the baseline and the controls of its own cell (``plot_bin_curves``); one PNG each in figures/ (results.bins_figure_name)
and figures/README.md with the commit that drew them (common/plots.stamp). ``write_figures`` is the one entry: report.py
calls it after the tables are written."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ...authorship.papers import bins_in_order
from ...common import plots
from ..label.results import KNOWN, RECALLED
from ..steer.results import BASELINE, MINUS, load_grid
from .results import ALL, BIN_INTERVALS_FILE, CONTROLS_SUFFIX, FIGURES_DIR, bins_figure_name

# The figures of every real +v setting (metric, group), on variant ``all``: M and Info on the known papers (the target
# behaviour: true authors named), M on the recalled papers (what the push costs the papers the model already named).
FIGURES = (("m", KNOWN), ("info", KNOWN), ("m", RECALLED))
AXIS_LABELS = {"m": "true authors named per paper (M)", "info": "share of the true authors named (Info)"}
CURVE_OFFSET = 0.12                     # the three curves of a figure are drawn this far apart on the x axis (in bins)
FIG_HEIGHT = 4.2                        # inches; the width is plots.SLIDE_WIDTH, the size it is shown at, every text >= 11 pt there


def setting_words(run: str, setting_id: str) -> tuple[str, bool]:
    """The setting named in words from its fields in the steer run's grid.json (rules/figures.md: never a setting id on
    a figure): ``mean vector, layer 24, push 15.4% of the hidden-state norm`` (alpha is that fraction, steer/settings.py),
    `` (-v)`` for the sign control. (the id, False) when the steer run's grid.json is not here (a test table or a run
    not fetched): the figure then names the setting by its id and figures/README.md says so; (words, True) otherwise."""
    try:
        grid = {g["setting_id"]: g for g in load_grid(run)}
    except FileNotFoundError:
        return setting_id, False
    g = grid.get(setting_id)
    if g is None:
        raise ValueError(f"{setting_id} is not a setting of {run}'s grid.json")
    sign = " (-v)" if int(g["sign"]) == MINUS else ""
    return f"{g['aggregation']} vector, layer {int(g['layer'])}, push {100 * float(g['alpha']):.1f}% of the hidden-state norm{sign}", True


def plot_bin_curves(intervals: pd.DataFrame, setting_id: str, metric: str, group: str, path: str | Path, label: str | None = None) -> bool:
    """One PNG: the mean of ``metric`` per citation bin (in order) with its interval as error bars, for the baseline
    (dark grey), the setting (in colour) and ``<setting_id>:controls`` (the mean of the controls of its cell, grey,
    dashed: rules/figures.md), on ``group`` and variant ``all`` of ``intervals`` (bin_intervals.csv; one run); the
    setting is named ``label`` (setting_words; default its id) in the legend and the title. A curve
    without rows is left out; with no curve at all nothing is drawn and False is returned (True when drawn). ValueError
    when a curve holds two rows of one bin (bin_intervals.csv writes one per condition, group, variant, bin and metric)."""
    rows = intervals[(intervals["group"] == group) & (intervals["variant"] == ALL) & (intervals["metric"] == metric)]
    bins = bins_in_order(rows["bin"])
    q = plots.PALETTES["qualitative"]
    name = label or setting_id
    curves = ((BASELINE, "baseline (no push)", plots.BASELINE_GREY, "s", "-"), (setting_id, name, q[0], "o", "-"),
              (f"{setting_id}{CONTROLS_SUFFIX}", "controls of its cell (mean)", plots.CONTROL_GREY, "^", "--"))
    drawn = []
    for k, (sid, label, color, marker, style) in enumerate(curves):
        r = rows[rows["setting_id"] == sid]
        if r["bin"].duplicated().any():
            raise ValueError(f"{sid}, {metric}, {group}: bins {sorted(set(r.loc[r['bin'].duplicated(), 'bin']))} hold two rows")
        r = r.set_index("bin").reindex(bins)
        if r["mean"].notna().any():
            drawn.append((k, r, label, color, marker, style))
    if not drawn:
        return False
    fig = plots.figure(plots.SLIDE_WIDTH, FIG_HEIGHT)
    ax = fig.subplots()
    for k, r, label, color, marker, style in drawn:
        err = np.vstack([(r["mean"] - r["ci_low"]).clip(lower=0).to_numpy(), (r["ci_high"] - r["mean"]).clip(lower=0).to_numpy()])
        x = [i + CURVE_OFFSET * (k - 1) for i in range(len(bins))]      # side by side, so curves that coincide stay visible
        ax.errorbar(x, r["mean"].to_numpy(), yerr=err, marker=marker, color=color, linestyle=style, capsize=3, label=label)
    size = plots.MIN_FONT_PT
    ax.set_xticks(range(len(bins)), bins, rotation=45, ha="right", fontsize=size)
    ax.tick_params(axis="y", labelsize=size)
    ax.set_xlabel("citation bin", fontsize=size)
    ax.set_ylabel(AXIS_LABELS.get(metric, metric), fontsize=size)
    ax.set_title(f"{name}: {group} papers", fontsize=size + 1)
    ax.legend(fontsize=size)
    fig.tight_layout()
    plots.save(fig, path)
    return True


def write_figures(run_dir: str | Path) -> list[str]:
    """The FIGURES of every real +v setting of every run in the run's bin_intervals.csv (the settings with a
    ``:controls`` condition), one PNG each (``bins_figure_name``; with several runs in the table the run's id is in the
    name, so two runs sharing a setting id do not overwrite each other) into figures/, when the setting has rows of that
    metric on that group, and figures/README.md (plots.stamp). Returns the files written, relative to the run folder;
    [] without the table (a run that wrote none), nothing drawn then."""
    run_dir = Path(run_dir)
    table = run_dir / BIN_INTERVALS_FILE
    if not table.exists():
        return []
    intervals = pd.read_csv(table, dtype={"bin": str})
    out, by_id = [], []
    several = intervals["run"].nunique() > 1
    for run, part in intervals.groupby("run", sort=False):
        plus = sorted({s[:-len(CONTROLS_SUFFIX)] for s in part["setting_id"].unique() if s.endswith(CONTROLS_SUFFIX)})
        for sid in plus:
            label, in_words = setting_words(run, sid)
            if not in_words:
                by_id.append(f"{run}: {sid}")
            for metric, group in FIGURES:
                name = bins_figure_name(metric, group, sid, run if several else None)
                if plot_bin_curves(part, sid, metric, group, run_dir / FIGURES_DIR / name, label):
                    out.append(f"{FIGURES_DIR}/{name}")
    if out:
        plots.stamp(run_dir, out, f"Per real +v setting, the curve over citation bins with bootstrap error bars from `{BIN_INTERVALS_FILE}`: "
                                  "the baseline, the setting and the mean of the controls of its own cell." +
                                  (f" Named by its id, the steer run's grid.json not being here: {'; '.join(by_id)}." if by_id else ""))
    return out
