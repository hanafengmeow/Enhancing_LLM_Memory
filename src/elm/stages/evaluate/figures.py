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
from ..steer.results import BASELINE
from .results import ALL, BIN_INTERVALS_FILE, CONTROLS_SUFFIX, FIGURES_DIR, bins_figure_name

# The figures of every real +v setting (metric, group), on variant ``all``: M and Info on the known papers (the target
# behaviour: true authors named), M on the recalled papers (what the push costs the papers the model already named).
FIGURES = (("m", KNOWN), ("info", KNOWN), ("m", RECALLED))
AXIS_LABELS = {"m": "true authors named per paper (M)", "info": "share of the true authors named (Info)"}
CURVE_OFFSET = 0.12                     # the three curves of a figure are drawn this far apart on the x axis (in bins)


def plot_bin_curves(intervals: pd.DataFrame, setting_id: str, metric: str, group: str, path: str | Path) -> None:
    """One PNG: the mean of ``metric`` per citation bin (in order) with its interval as error bars, for the baseline,
    the setting and ``<setting_id>:controls`` (the mean of the controls of its cell), on ``group`` and variant ``all``
    of ``intervals`` (bin_intervals.csv; one run). A curve without rows is left out of the figure."""
    rows = intervals[(intervals["group"] == group) & (intervals["variant"] == ALL) & (intervals["metric"] == metric)]
    bins = bins_in_order(rows["bin"])
    fig = plots.figure(8, 4.5)
    ax = fig.subplots()
    q = plots.PALETTES["qualitative"]
    curves = ((BASELINE, "baseline (no push)", plots.CONTROL_GREY, "s"), (setting_id, setting_id, q[0], "o"),
              (f"{setting_id}{CONTROLS_SUFFIX}", "controls of its cell (mean)", q[1], "^"))
    for k, (sid, label, color, marker) in enumerate(curves):
        r = rows[rows["setting_id"] == sid].drop_duplicates("bin").set_index("bin").reindex(bins)
        if r["mean"].notna().any():
            err = np.vstack([(r["mean"] - r["ci_low"]).clip(lower=0).to_numpy(), (r["ci_high"] - r["mean"]).clip(lower=0).to_numpy()])
            x = [i + CURVE_OFFSET * (k - 1) for i in range(len(bins))]      # side by side, so curves that coincide stay visible
            ax.errorbar(x, r["mean"].to_numpy(), yerr=err, marker=marker, color=color, capsize=3, label=label)
    ax.set_xticks(range(len(bins)), bins, rotation=45, ha="right")
    ax.set_xlabel("citation bin")
    ax.set_ylabel(AXIS_LABELS.get(metric, metric))
    ax.set_title(f"{setting_id} on {group} papers")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize="small")
    fig.tight_layout()
    plots.save(fig, path)


def write_figures(run_dir: str | Path) -> list[str]:
    """The FIGURES of every real +v setting of every run in the run's bin_intervals.csv (the settings with a
    ``:controls`` condition), one PNG each (``bins_figure_name``) into figures/, when the setting has rows on that
    group, and figures/README.md (plots.stamp). Returns the files written, relative to the run folder; [] without the
    table (a run that wrote none), nothing drawn then."""
    run_dir = Path(run_dir)
    table = run_dir / BIN_INTERVALS_FILE
    if not table.exists():
        return []
    intervals = pd.read_csv(table, dtype={"bin": str})
    out = []
    for run, part in intervals.groupby("run", sort=False):
        plus = sorted({s[:-len(CONTROLS_SUFFIX)] for s in part["setting_id"].unique() if s.endswith(CONTROLS_SUFFIX)})
        for sid in plus:
            for metric, group in FIGURES:
                if not ((part["setting_id"] == sid) & (part["group"] == group) & (part["variant"] == ALL)).any():
                    continue
                name = bins_figure_name(metric, group, sid)
                plot_bin_curves(part, sid, metric, group, run_dir / FIGURES_DIR / name)
                out.append(f"{FIGURES_DIR}/{name}")
    if out:
        plots.stamp(run_dir, out, f"Per real +v setting, the curve over citation bins with bootstrap error bars from `{BIN_INTERVALS_FILE}`: "
                                  "the baseline, the setting and the mean of the controls of its own cell.")
    return out
