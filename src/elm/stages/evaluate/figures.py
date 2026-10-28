"""The figures of an evaluate run, drawn from its own bin_intervals.csv (never from an in-memory table, so
``scripts/figures.py <run>`` draws the same ones again): for every real +v setting of every steer run the curve over
citation bins with error bars of M and Info on the known papers and of M on the recalled papers, the setting against
the baseline and the controls of its own cell (``plot_bin_curves``); one PNG each in figures/ (results.bins_figure_name)
and figures/README.md with the commit that drew them (common/plots.stamp). ``write_figures`` is the one entry: report.py
calls it after the tables are written."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from ...authorship.papers import bins_in_order
from ...common import plots
from ...common.runs import resolve_run
from ..label.results import KNOWN, RECALLED
from ..steer.results import BASELINE, load_alpha_reference, load_grid, load_vectors_runs
from ..vectors.results import MANIFEST_FILE, relative_norms, run_methods
from .results import ALL, BIN_INTERVALS_FILE, CONTROLS_SUFFIX, FIGURES_DIR, bins_figure_name

# The figures of every real +v setting (metric, group), on variant ``all``: M and Info on the known papers (the target
# behaviour: true authors named), M on the recalled papers (what the push costs the papers the model already named).
FIGURES = (("m", KNOWN), ("info", KNOWN), ("m", RECALLED))
AXIS_LABELS = {"m": "true authors named per paper (M)", "info": "share of the true authors named (Info)"}
CURVE_OFFSET = 0.12                     # the three curves of a figure are drawn this far apart on the x axis (in bins)
FIG_HEIGHT = 4.2                        # inches; the width is plots.SLIDE_WIDTH, the size it is shown at, every text >= 11 pt there


class Named(NamedTuple):
    """How a figure names a setting: ``label`` in its title and legend, ``share`` (the push as a share of the
    hidden-state norm, for the caption; None without the grid), ``by_id`` when it fell back to the id, ``no_multiple``
    (why the multiple of the natural norm is not known, or None): both recorded in figures/README.md."""
    label: str
    share: float | None
    by_id: bool
    no_multiple: str | None = None


def natural_multiple(run: str, layer: int, alpha: float) -> tuple[float | None, str | None]:
    """The push ``alpha`` (a fraction of the typical hidden-state norm, steer/settings.py) as a multiple of the natural
    norm of the steer run's reference vector at ``layer``: alpha / (natural / typical), the inverse of
    steer/settings.layer_alphas, through the stages' loaders (steer/results.load_vectors_runs, load_alpha_reference;
    vectors/results.run_methods, relative_norms), the vectors run chosen by its vectors' method as the steer stage does.
    (the multiple, None), or (None, why) when the run card or the reference method's vectors run is not here."""
    reference = load_alpha_reference(run)
    if not reference:
        return None, f"{run}'s run.json (or its alpha_reference) is not here"
    for ref in load_vectors_runs(run):
        if (resolve_run(ref) / MANIFEST_FILE).exists() and reference["method"] in run_methods(ref):
            return float(alpha) / relative_norms(ref, reference["aggregation"])[layer], None
    return None, f"no vectors run of method {reference['method']} of {run} is here ({', '.join(load_vectors_runs(run)) or 'none named'})"


def setting_words(run: str, setting_id: str) -> Named:
    """The setting named in words from its fields in the steer run's grid.json (rules/figures.md: never a setting id on
    a figure; the strength as a multiple of the natural norm, the share of the hidden-state norm in the caption):
    ``mean vector, layer 24, 2x natural norm`` (``natural_multiple``; ``push 15.4% of the hidden-state norm`` when the
    multiple is not known, the reason recorded). The id, recorded as such, when the steer run's grid.json is not here
    (a test table, a run not fetched). ValueError when the grid is here but lacks the setting."""
    try:
        grid = {g["setting_id"]: g for g in load_grid(run)}
    except FileNotFoundError:
        return Named(setting_id, None, True)
    g = grid.get(setting_id)
    if g is None:
        raise ValueError(f"{setting_id} is not a setting of {run}'s grid.json")
    share = float(g["alpha"])
    k, why = natural_multiple(run, int(g["layer"]), share)
    push = f"{k:.3g}x natural norm" if k is not None else f"push {100 * share:.1f}% of the hidden-state norm"
    return Named(f"{g['aggregation']} vector, layer {int(g['layer'])}, {push}", share, False, why)


def plot_bin_curves(intervals: pd.DataFrame, setting_id: str, metric: str, group: str, path: str | Path, label: str | None = None,
                    run_name: str | None = None) -> bool:
    """One PNG: the mean of ``metric`` per citation bin (in order) with its interval as error bars, for the baseline
    (dark grey), the setting (in colour) and ``<setting_id>:controls`` (the mean of the controls of its cell, grey,
    dashed: rules/figures.md), on ``group`` and variant ``all`` of ``intervals`` (bin_intervals.csv; one run); the
    setting is named ``label`` (setting_words; default its id) in the legend and the title, the title naming
    ``run_name`` too (several steer runs in one table). A curve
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
    ax.set_title(f"{name}: {group} papers" + (f" ({run_name})" if run_name else ""), fontsize=size + 1)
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
    out, by_id, shares = [], [], []
    several = intervals["run"].nunique() > 1
    for run, part in intervals.groupby("run", sort=False):
        plus = sorted({s[:-len(CONTROLS_SUFFIX)] for s in part["setting_id"].unique() if s.endswith(CONTROLS_SUFFIX)})
        for sid in plus:
            named = setting_words(run, sid)
            if named.by_id:
                by_id.append(f"{run}: {sid}")
            if named.no_multiple:
                shares.append(f"{named.label}: the multiple of the natural norm is not known ({named.no_multiple})")
            elif named.share is not None:
                shares.append(f"{named.label} = a push of {100 * named.share:.1f}% of the hidden-state norm")
            for metric, group in FIGURES:
                name = bins_figure_name(metric, group, sid, run if several else None)
                if plot_bin_curves(part, sid, metric, group, run_dir / FIGURES_DIR / name, named.label, Path(run).name if several else None):
                    out.append(f"{FIGURES_DIR}/{name}")
    if out:
        plots.stamp(run_dir, out, f"Per real +v setting, the curve over citation bins with bootstrap error bars from `{BIN_INTERVALS_FILE}`: "
                                  "the baseline, the setting and the mean of the controls of its own cell." +
                                  (f" The strength: {'; '.join(shares)}." if shares else "") +
                                  (f" Named by its id, the steer run's grid.json not being here: {'; '.join(by_id)}." if by_id else ""))
    return out
