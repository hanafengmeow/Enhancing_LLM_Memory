"""The figures of an evaluate run (elm.stages.evaluate.figures): drawn from the run's own bin_intervals.csv into
figures/, with figures/README.md naming the commit; nothing without the table."""

import pandas as pd

from elm.stages.evaluate import figures
from elm.stages.evaluate.results import BIN_INTERVAL_COLUMNS, BIN_INTERVALS_FILE

V = "real-c1-mean-L4-a0.1-p1gen-plus"


def _intervals(groups=("known",)) -> pd.DataFrame:
    """Two bins, metric m on ``groups``: the baseline, v and v:controls; v on bin 257-512 only."""
    rows = []
    for g in groups:
        for sid, kind, means in (("baseline", "baseline", {"0-2": 0.1, "257-512": 0.5}), (V, "real", {"257-512": 1.2}),
                                 (f"{V}:controls", "controls", {"0-2": 0.2, "257-512": 0.6})):
            for b, mean in means.items():
                rows.append({"run": "steer/x", "setting_id": sid, "kind": kind, "group": g, "variant": "all", "bin": b, "metric": "m",
                             "n": 5, "mean": mean, "ci_low": mean - 0.1, "ci_high": mean + 0.2})
    return pd.DataFrame(rows, columns=list(BIN_INTERVAL_COLUMNS))


def test_plot_bin_curves_writes_a_png(tmp_dir):
    path = tmp_dir / "bins.png"
    figures.plot_bin_curves(_intervals(), V, "m", "known", path)
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and path.stat().st_size > 1000
    assert not figures.plot_bin_curves(_intervals().iloc[:0], V, "m", "known", tmp_dir / "empty.png")    # no rows: no figure (AC-11)
    assert not (tmp_dir / "empty.png").exists()


def test_write_figures_reads_the_csv_of_the_run_folder(tmp_dir):
    run = tmp_dir / "run"
    run.mkdir()
    assert figures.write_figures(run) == [] and not (run / "figures").exists()                      # no table: nothing drawn
    _intervals(("known", "recalled")).to_csv(run / BIN_INTERVALS_FILE, index=False)
    written = figures.write_figures(run)
    assert written == [f"figures/bins_m_known_{V}.png", f"figures/bins_m_recalled_{V}.png"]          # no info rows: no info figure (AC-11)
    assert all((run / f).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" for f in written)
    readme = (run / "figures" / "README.md").read_text(encoding="utf-8")
    assert "Code commit that drew them" in readme and f"- `figures/bins_m_recalled_{V}.png`" in readme and BIN_INTERVALS_FILE in readme
    assert figures.write_figures(run) == written                                                   # drawn again: the same files


def test_no_figure_without_data_and_two_rows_of_a_bin_are_refused(tmp_dir):
    """Review of 2026-10-27, AC-11: a metric without rows got an empty figure, and ``drop_duplicates("bin")`` kept the
    first of two rows of one bin silently; now no figure is drawn without data and two rows of a bin are refused."""
    import pytest

    assert not figures.plot_bin_curves(_intervals(), V, "info", "known", tmp_dir / "info.png") and not (tmp_dir / "info.png").exists()
    doubled = pd.concat([_intervals(), _intervals().iloc[:1].assign(mean=0.9)], ignore_index=True)
    with pytest.raises(ValueError, match="hold two rows"):
        figures.plot_bin_curves(doubled, V, "m", "known", tmp_dir / "d.png")


def test_two_runs_sharing_a_setting_get_two_figures(tmp_dir):
    """Review of 2026-10-27, AC-2: the figure name lacked the run, so two steer runs read by one evaluate run with the
    same setting id overwrote each other; with several runs the steer run's id is in the name."""
    run = tmp_dir / "run"
    run.mkdir()
    pd.concat([_intervals(), _intervals().assign(run="steer/y")], ignore_index=True).to_csv(run / BIN_INTERVALS_FILE, index=False)
    assert figures.write_figures(run) == [f"figures/bins_m_known_x_{V}.png", f"figures/bins_m_known_y_{V}.png"]


def test_the_controls_curve_is_grey_and_the_text_readable_where_shown(tmp_dir, monkeypatch):
    """rules/figures.md (review of 2026-10-27, SE-3 and AC-6b): the controls and the baseline in grey, the setting in a
    colour; every visible text >= 11 pt at the width the figure is shown (the canvas is drawn at plots.SLIDE_WIDTH)."""
    from matplotlib.text import Text

    from elm.common import plots

    drawn = {}
    monkeypatch.setattr(figures.plots, "save", lambda fig, path: drawn.setdefault("fig", fig))
    assert figures.plot_bin_curves(_intervals(), V, "m", "known", tmp_dir / "x.png")
    fig = drawn["fig"]
    legend = {c.get_label(): c.lines[0].get_color() for c in fig.axes[0].containers}       # one errorbar container per curve
    assert legend["controls of its cell (mean)"] == plots.CONTROL_GREY and legend["baseline (no push)"] == plots.BASELINE_GREY
    assert legend[V] == plots.PALETTES["qualitative"][0]
    sizes = [t.get_fontsize() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    assert fig.get_figwidth() == plots.SLIDE_WIDTH and min(sizes) * plots.SLIDE_WIDTH / fig.get_figwidth() >= plots.MIN_FONT_PT


def test_the_setting_is_named_in_words_from_its_steer_runs_grid(tmp_dir, monkeypatch):
    """rules/figures.md (review of 2026-10-27, AC-6b): no setting id on a figure. With the steer run's grid.json here the
    title and the legend name the setting from its fields; without it the id is kept and figures/README.md says so."""
    import json

    steer = tmp_dir / "steer_run"
    steer.mkdir()
    (steer / "grid.json").write_text(json.dumps([{"setting_id": V, "kind": "real", "method": "c1", "aggregation": "mean", "seed": 0,
                                                    "layer": 4, "alpha": 0.1544, "position": "p1_and_generated", "sign": 1}]), encoding="utf-8")
    words = "mean vector, layer 4, push 15.4% of the hidden-state norm"
    assert figures.setting_words(str(steer), V) == (words, True)
    assert figures.setting_words(str(tmp_dir / "nowhere"), V) == (V, False)
    drawn = {}
    monkeypatch.setattr(figures.plots, "save", lambda fig, path: drawn.setdefault("fig", fig))
    run = tmp_dir / "run"
    run.mkdir()
    _intervals().assign(run=str(steer)).to_csv(run / BIN_INTERVALS_FILE, index=False)
    figures.write_figures(run)
    ax = drawn["fig"].axes[0]
    texts = [ax.get_title(), *(t.get_text() for t in ax.get_legend().get_texts())]
    assert words in ax.get_title() and words in texts and not any(V in t for t in texts)
    other = tmp_dir / "other"
    other.mkdir()
    _intervals().to_csv(other / BIN_INTERVALS_FILE, index=False)                # run steer/x: no grid.json here
    figures.write_figures(other)
    assert f"Named by its id, the steer run's grid.json not being here: steer/x: {V}." in (other / "figures" / "README.md").read_text(encoding="utf-8")
