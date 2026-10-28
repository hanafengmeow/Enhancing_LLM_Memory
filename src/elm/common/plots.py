"""The plumbing every figure shares (no model or task knowledge, like the rest of common/): a matplotlib Figure drawn
off screen (the Agg canvas: no display, the same PNG on the laptop and in a cluster job), the save with one dpi, and
the stamp of a run's figures folder, ``figures/README.md``: the PNGs drawn and the code commit that drew them. A figure
is derived from the run's own tables and may be drawn again by a later commit (data.md: figures/ is the one part of a
finished run that may be redrawn); the README says which commit drew the ones there now (provenance.git_info, the
commit the run cards record) and whether the code had uncommitted changes."""

from __future__ import annotations

from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .files import write_text_atomic
from .provenance import DIRTY_WARNING, git_info
from .runs import RUN_CARD, UpstreamError, read_run_card

FIGURES_DIR = "figures"          # the figures folder of every run (data.md), next to its tables
FIGURES_README = "README.md"     # written by ``stamp`` into FIGURES_DIR
FIGURE_DPI = 150

# Colours from colorbrewer2.org (the advisor's lectures, .claude/rules/figures.md): the one place their hex codes live.
# Pick by the nature of the data: QUALITATIVE for categories (Dark2; with a marker per series), DIVERGING around a
# meaningful 0 (RdBu), SEQUENTIAL for ordered values (BuGn, light = low; its lightest class is a fill only).
PALETTES = {
    "qualitative": ("#1b9e77", "#d95f02", "#7570b3", "#e7298a"),          # Dark2, 4 classes
    "diverging": ("#ca0020", "#f4a582", "#f7f7f7", "#92c5de", "#0571b0"),  # RdBu, 5 classes
    "sequential": ("#edf8fb", "#b2e2e2", "#66c2a4", "#2ca25f", "#006d2c"), # BuGn, 5 classes
}
CONTROL_GREY = "#737373"         # baselines and controls: grey, so the tested setting is the one in colour
BASELINE_GREY = "#252525"        # the no-push curve, darker than the controls' so the two greys stay apart
SLIDE_WIDTH = 9.4                # inches: a 10 in wide slide less 0.3 in margins (the figure pages of the deck of 2026-10-26);
                                 # a figure for a slide is drawn at this width, so its text keeps its size there
MIN_FONT_PT = 11                 # rules/figures.md: every text >= 11 pt at the size the figure is shown
CONTROL_BAND = "#d9d9d9"


def figure(width: float, height: float) -> Figure:
    """An empty Figure of ``width`` x ``height`` inches with the Agg canvas attached (no pyplot, no display)."""
    fig = Figure(figsize=(width, height))
    FigureCanvasAgg(fig)
    return fig


def save(fig: Figure, path: str | Path, dpi: int = FIGURE_DPI) -> Path:
    """The figure as a PNG at ``path`` (its folder is made), tight around its content."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    return path


def _figures_warning(warning: str) -> str:
    """git_info's warning said of the figures: a dirty tree is "when the figures were drawn"; any other cause (no git
    repository, git state unreadable) is printed as it is."""
    return "uncommitted code changes when the figures were drawn" if warning == DIRTY_WARNING else warning


def stamp(run_dir: str | Path, files: list[str], what: str) -> Path:
    """``figures/README.md`` of a run: ``what`` (one sentence: what the figures show and which table they are drawn
    from), the files drawn (relative to the run folder) and the code commit that drew them. Written atomically;
    returns its path (a stage with nothing to draw does not call it)."""
    info = git_info()
    commit = info.get("git_commit") or "unknown (not a git repository)"
    warning = info.get("code_warning")
    lines = [f"# Figures of `{Path(run_dir).name}`", "", what, "",
             "Drawn from the run's own tables by the stage's `figures.py` (`scripts/figures.py <run>` draws them again); "
             "the tables are the record, the figures may be redrawn by a later commit.", "",
             f"- Code commit that drew them: `{commit}`" + (f" ({_figures_warning(warning)})" if warning else ""),
             *[f"- `{f}`" for f in files], ""]
    out = Path(run_dir) / FIGURES_DIR / FIGURES_README
    out.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(out, "\n".join(lines))
    return out


def stage_of(run_dir: str | Path, allowed) -> str:
    """The stage whose figures.py draws the run (run.json ``step``): scripts/figures.py picks the writer by it.
    UpstreamError without run.json, or for a stage not in ``allowed`` (the stages that have figures)."""
    if (card := read_run_card(run_dir)) is None:
        raise UpstreamError(f"{run_dir} is not a run (it has no {RUN_CARD})")
    if card.get("step") not in allowed:
        raise UpstreamError(f"{run_dir} is a run of stage {card.get('step')!r}, which has no figures (stages with figures: {', '.join(allowed)})")
    return card.get("step")
