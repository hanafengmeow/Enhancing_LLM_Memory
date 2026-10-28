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


def test_the_stamp_says_when_the_code_was_uncommitted(tmp_dir, monkeypatch):
    """A figures/README.md drawn with uncommitted code says so for the figures, not for the run card (review of
    2026-10-27, AC-4: it said "when the run card was written")."""
    monkeypatch.setattr(plots, "git_info", lambda: {"git_commit": "abc1234", "code_warning": plots.DIRTY_WARNING})
    text = plots.stamp(tmp_dir / "run", ["figures/a.png"], "A line.").read_text(encoding="utf-8")
    assert "`abc1234` (uncommitted code changes when the figures were drawn)" in text and "run card" not in text
    for cause in ("the project is not a git repository: the code version is not recorded", "could not read git state: boom"):
        monkeypatch.setattr(plots, "git_info", lambda cause=cause: {"git_commit": None, "code_warning": cause})
        text = plots.stamp(tmp_dir / "run", ["figures/a.png"], "A line.").read_text(encoding="utf-8")
        assert f"({cause})" in text and "when the figures were drawn" not in text      # the cause itself, not "uncommitted"


def test_stage_of_names_the_stage_that_draws_a_run_and_refuses_what_is_no_run(tmp_dir):
    """common/plots.stage_of, moved out of scripts/figures.py (review of 2026-10-27, CL-6: no logic in scripts)."""
    import json

    import pytest

    from elm.common.runs import UpstreamError

    run = tmp_dir / "r"
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"run_id": "r", "step": "evaluate"}), encoding="utf-8")
    assert plots.stage_of(run, ("evaluate", "analysis")) == "evaluate"
    with pytest.raises(UpstreamError, match="stage 'evaluate', which has no figures"):
        plots.stage_of(run, ("analysis",))
    with pytest.raises(UpstreamError, match="has no run.json"):
        plots.stage_of(tmp_dir / "nowhere", ("analysis",))
