"""The figures of an evaluate run, drawn from its own summary.csv, contrasts.csv and found.csv (redrawn by
gen_select/scripts/evaluate/figures.py), in the style of the project's report figures (.claude/rules/figures.md; the
results session's make_figures.py of 2026-10-31): ColorBrewer colours, the greedy baseline in dark grey and dashed, an
ordered series (k) in a sequential scheme light to dark, categories (cold, mid, hot) in Dark2 with a marker each,
95% intervals as error bars, Linux Libertine, no top or right spine, text of at least 11 pt.

The colour codes are copied from src/elm/common/plots.py (PALETTES, BASELINE_GREY), which an experiment may not import
(structure.md 6) and core/ does not hold yet.

Greedy and the sampled settings are scored on the same papers, so figures 1 and 2, which compare each setting with
greedy, draw each setting minus greedy paper by paper with its paired 95% percentile bootstrap interval (contrasts.csv):
an interval that clears 0 says the setting differs from greedy, which two overlapping per-setting intervals cannot say
(Gemini audit GS-1, 2026-11-30). Figures 3 and 4 compare no setting with greedy and draw the pointwise 95% interval over
papers (summary.csv, found.csv).

1. pooled.png: rows names written, M, HR2, each minus greedy (same papers); one column per temperature; x = the 13
   citation bins on a cold (0-32 citations) / mid (33-512) / hot (513+) background; a dashed line at 0 = greedy; lines:
   (a) the mean per answer, (b) the pooled list of k answers for each k of figure_ks.
2. best.png: the same with (c) the best of k answers (the maximum-M oracle).
3. cost.png: x = k; rows M and U (true authors named and missed, per paper), H (made-up names), HR2 of the pooled list;
   one line per group (cold, mid, hot) and all papers.
4. found.png: x = the bins; among the papers whose greedy answer named no true author, the share that k sampled
   answers name at least one, one line per k of figure_ks.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from shared_core.common.files import write_text_atomic
from shared_core.common.provenance import git_info

from .estimators import ANSWER, BEST, POOLED
from .results import ALL_PAPERS, GREEDY

FIGURES_DIR = "figures"
DPI = 200
FONT_PT = 11
LIBERTINE = Path("/usr/local/texlive/2025/texmf-dist/fonts/opentype/public/libertine")
FONT = "Linux Libertine O"
BASELINE_GREY = "#252525"                                        # the greedy baseline (plots.py: the no-push curve)
ANSWER_COLOUR = "#d95f02"                                        # Dark2 2: (a), one sampled answer
SEQUENTIAL = ("#99d8c9", "#66c2a4", "#41ae76", "#238b45", "#005824")  # BuGn 6 classes but the lightest: k, light = small
GROUP_STYLE = {"cold": ("#1b9e77", "o"), "mid": ("#7570b3", "s"), "hot": ("#e7298a", "^"), ALL_PAPERS: (BASELINE_GREY, "D")}
BAND = ("#f0f0f0", "#ffffff", "#f0f0f0")                         # the cold / mid / hot background, left to right
ROW_LABEL = {"hr2": "HR2 (1 = no true author)", "h": "made-up people per paper\n(H, distinct; log)"}   # figure 3
DIFF_LABEL = {                                                   # figures 1 and 2: each setting minus greedy
    "n_names": "names written per paper (pooled:\ndistinct people), minus greedy, same papers",
    "m": "true authors named per paper (M),\nminus greedy, same papers",
    "hr2": "HR2 minus greedy, same papers\n(above 0 = worse: more made-up names\nor more true authors missed)"}


def _style() -> None:
    """Linux Libertine registered from TeX Live (refused when it is not there: no silent change of font)."""
    files = [LIBERTINE / f for f in ("LinLibertine_R.otf", "LinLibertine_RB.otf", "LinLibertine_RI.otf")]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"the report font is missing: {missing}")
    for f in files:
        font_manager.fontManager.addfont(str(f))
    matplotlib.rcParams.update({
        "font.family": FONT, "font.size": FONT_PT, "axes.titlesize": FONT_PT, "axes.labelsize": FONT_PT,
        "xtick.labelsize": FONT_PT, "ytick.labelsize": FONT_PT, "legend.fontsize": FONT_PT,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03, "pdf.fonttype": 42})


def _figure(w: float, h: float) -> Figure:
    fig = Figure(figsize=(w, h), layout="constrained")
    FigureCanvasAgg(fig)
    return fig


def _settings(summary: pd.DataFrame) -> list[tuple[str, float]]:
    s = summary[summary["setting"] != GREEDY][["setting", "temperature"]].drop_duplicates().sort_values("temperature")
    return list(s.itertuples(index=False, name=None))


def _bands(ax, groups: dict, bins: list[str], label: bool) -> None:
    start = 0
    for (name, members), colour in zip(groups.items(), BAND):
        ax.axvspan(start - 0.5, start + len(members) - 0.5, color=colour, zorder=0, lw=0)
        if label:
            ax.text(start + len(members) / 2 - 0.5, 1.01, name, transform=ax.get_xaxis_transform(), ha="center",
                    va="bottom", color="#737373")
        start += len(members)


def _line(ax, part: pd.DataFrame, x, colour: str, marker: str, label: str, dx: float = 0.0, dashed: bool = False):
    """The means as a line with markers and each 95% interval as a vertical segment from its low to its high end (a
    percentile interval need not hold the mean, so the segments are drawn apart from it)."""
    x = np.asarray(x, dtype=float) + dx
    mean, lo, hi = (part[c].to_numpy(float) for c in ("mean", "ci_low", "ci_high"))
    ax.plot(x, mean, color=colour, marker=marker, ms=3.5, lw=1.2, ls="--" if dashed else "-", label=label)
    ax.vlines(x, lo, hi, color=colour, lw=0.8)


def _titles(settings: dict) -> dict:
    """temperature -> "temperature t (n answers per paper)" from the run's settings.sample_runs."""
    return {float(r["temperature"]): f"temperature {float(r['temperature']):g} ({r['n_samples']} answers)"
            for r in settings.get("sample_runs") or []}


def _pick(summary, setting, way, k, metric, groups) -> pd.DataFrame:
    s = summary[(summary["setting"] == setting) & (summary["way"] == way) & (summary["metric"] == metric)]
    s = s[s["k"].isna()] if k is None else s[s["k"] == k]
    return s.set_index("group").reindex(groups)


def _bin_grid(contrasts: pd.DataFrame, settings: dict, way: str, file: Path, what: str) -> Path:
    """Each setting minus greedy per bin with its paired interval (contrasts.csv); greedy is the dashed line at 0."""
    rows, cols = ("n_names", "m", "hr2"), _settings(contrasts)
    bins, ks = settings["bins"], settings["figure_ks"]
    fig = _figure(3.2 * len(cols) + 1.2, 2.7 * len(rows) + 0.6)
    axes = fig.subplots(len(rows), len(cols), sharex=True, sharey="row", squeeze=False)
    x = np.arange(len(bins))
    for r, metric in enumerate(rows):
        for c, (setting, temp) in enumerate(cols):
            ax = axes[r][c]
            _bands(ax, settings["groups"], bins, label=r == 0)
            ax.axhline(0, color=BASELINE_GREY, lw=1.0, ls="--", label="greedy (one answer) = 0")
            _line(ax, _pick(contrasts, setting, ANSWER, None, metric, bins), x, ANSWER_COLOUR, "o", "(a) one sampled answer, mean", -0.12)
            for j, k in enumerate(ks):
                part = _pick(contrasts, setting, way, k, metric, bins)
                if part["mean"].notna().any():
                    _line(ax, part, x, SEQUENTIAL[j % len(SEQUENTIAL)], "D", f"{what}, k = {k}", 0.12 * j)
            if r == 0:
                ax.set_title(_titles(settings).get(float(temp), f"temperature {temp:g}"), pad=20)
            if c == 0:
                ax.set_ylabel(DIFF_LABEL[metric])
            ax.grid(axis="y", color="#e0e0e0", lw=0.5)
            ax.set_xticks(x, bins, rotation=60, ha="right")
            if r == len(rows) - 1:
                ax.set_xlabel("citation bin (citations)")
    handles, labels = axes[0][-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=min(len(labels), 4), frameon=False)
    fig.savefig(file, dpi=DPI)
    return file


def _cost(summary: pd.DataFrame, settings: dict, file: Path) -> Path:
    cols = _settings(summary)
    groups = [*settings["groups"], ALL_PAPERS]
    fig = _figure(3.2 * len(cols) + 1.2, 2.7 * 3 + 0.6)
    axes = fig.subplots(3, len(cols), sharey="row", squeeze=False)
    for c, (setting, temp) in enumerate(cols):
        s = summary[(summary["setting"] == setting) & (summary["way"] == POOLED)]
        for r, metrics in enumerate((("m", "u"), ("h",), ("hr2",))):
            ax = axes[r][c]
            for g in groups:
                colour, marker = GROUP_STYLE[g]
                for metric in metrics:
                    part = s[(s["group"] == g) & (s["metric"] == metric)].sort_values("k")
                    label = f"{g}, {'U (missed)' if metric == 'u' else metric.upper()}" if r == 0 else g
                    _line(ax, part, part["k"], colour, marker, label, dashed=metric == "u")
            if r == 0:
                ax.set_title(_titles(settings).get(float(temp), f"temperature {temp:g}"))
            if c == 0:
                ax.set_ylabel(("true authors per paper\nM named (solid), U missed (dashed)", ROW_LABEL["h"],
                               ROW_LABEL["hr2"])[r])
            if r == 2:
                ax.set_xlabel("k, answers pooled")
            ax.grid(axis="y", color="#e0e0e0", lw=0.5)
        axes[1][c].set_yscale("log")
    handles, labels = axes[0][-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    fig.savefig(file, dpi=DPI)
    return file


def _found(found: pd.DataFrame, settings: dict, file: Path) -> Path:
    bins, ks = settings["bins"], settings["figure_ks"]
    cols = list(found[["setting", "temperature"]].drop_duplicates().sort_values("temperature").itertuples(index=False, name=None))
    fig = _figure(3.2 * len(cols) + 1.2, 3.4)
    axes = fig.subplots(1, len(cols), sharey=True, squeeze=False)[0]
    x = np.arange(len(bins))
    for c, (setting, temp) in enumerate(cols):
        ax = axes[c]
        _bands(ax, settings["groups"], bins, label=True)
        for j, k in enumerate(ks):
            part = found[(found["setting"] == setting) & (found["k"] == k)].set_index("group").reindex(bins)
            if part["share"].notna().any():
                _line(ax, part.rename(columns={"share": "mean"}), x, SEQUENTIAL[j % len(SEQUENTIAL)], "D", f"k = {k}", 0.1 * j)
        ax.set_title(_titles(settings).get(float(temp), f"temperature {temp:g}"), pad=20)
        ax.set_xticks(x, bins, rotation=60, ha="right")
        ax.set_xlabel("citation bin (citations)")
        ax.grid(axis="y", color="#e0e0e0", lw=0.5)
    axes[0].set_ylabel("share of greedy-miss papers\nwith a true author in k answers")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False)
    fig.savefig(file, dpi=DPI)
    return file


def draw_figures(run_dir: str | Path, summary: pd.DataFrame, contrasts: pd.DataFrame, found: pd.DataFrame,
                 settings: dict) -> list[Path]:
    """The four figures (module docstring) into ``<run>/figures/`` and its README.md (what each shows, the commit)."""
    _style()
    out = Path(run_dir) / FIGURES_DIR
    out.mkdir(parents=True, exist_ok=True)
    files = [_bin_grid(contrasts, settings, POOLED, out / "pooled.png", "(b) pooled list of k answers"),
             _bin_grid(contrasts, settings, BEST, out / "best.png", "(c) best of k answers (max M)"),
             _cost(summary, settings, out / "cost.png"), _found(found, settings, out / "found.png")]
    info = git_info()
    write_text_atomic(out / "README.md", "\n".join([
        f"# Figures of `{Path(run_dir).name}`", "", __doc__.split("\n\n", 2)[2], "",
        f"Drawn from summary.csv, contrasts.csv and found.csv; code commit `{info.get('git_commit')}`"
        + (f" ({info['code_warning']})" if info.get("code_warning") else ""), "",
        *(f"- `{f.name}`" for f in files), ""]))
    return files
