"""The figure plumbing (elm.common.plots): a figure drawn off screen and saved as a PNG, and the stamp of a run's
figures folder with the code commit."""

from elm.common import plots
from elm.common.provenance import git_info


def test_figure_save_and_stamp(tmp_dir):
    fig = plots.figure(4, 3)
    fig.subplots().plot([0, 1], [1, 0])
    path = plots.save(fig, tmp_dir / "run" / "figures" / "a.png")
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and path.stat().st_size > 1000
    readme = plots.stamp(tmp_dir / "run", ["figures/a.png"], "A line.")
    assert readme == tmp_dir / "run" / plots.FIGURES_DIR / plots.FIGURES_README
    text = readme.read_text(encoding="utf-8")
    commit = git_info().get("git_commit") or "unknown (not a git repository)"
    assert "A line." in text and f"- Code commit that drew them: `{commit}`" in text and "- `figures/a.png`" in text
    assert "may be redrawn by a later commit" in text and plots.FIGURES_DIR == "figures"
