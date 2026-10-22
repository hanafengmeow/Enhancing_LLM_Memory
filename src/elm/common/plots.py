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
from .provenance import git_info

FIGURES_DIR = "figures"          # the figures folder of every run (data.md), next to its tables
FIGURES_README = "README.md"     # written by ``stamp`` into FIGURES_DIR
FIGURE_DPI = 150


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
             f"- Code commit that drew them: `{commit}`" + (f" ({warning})" if warning else ""),
             *[f"- `{f}`" for f in files], ""]
    out = Path(run_dir) / FIGURES_DIR / FIGURES_README
    out.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(out, "\n".join(lines))
    return out
