"""The figures of an analysis run (elm.stages.analysis.figures): the layer curves of an E5 run drawn from its own
e5_settings.csv (the toy run of test_steer_partial.py), nothing for a run without E5, a refusal for a look without the
intervals."""

import pandas as pd
import pytest

from elm.stages.analysis import figures
from elm.stages.analysis.results import SETTINGS, entry_file, layer_curves_name

from .test_steer_partial import _run

PNG = b"\x89PNG\r\n\x1a\n"


def test_an_e5_run_gets_its_layer_curves_from_its_own_tables(tmp_dir):
    out = _run(tmp_dir)
    files = [f"figures/{layer_curves_name(m, g)}" for m, g in (("m", "known"), ("info", "known"), ("m", "recalled"))]
    assert all((out / f).read_bytes()[:8] == PNG and (out / f).stat().st_size > 10_000 for f in files)   # drawn by the pipeline
    readme = (out / "figures" / "README.md").read_text(encoding="utf-8")
    assert "Code commit that drew them" in readme and all(f"- `{f}`" in readme for f in files) and entry_file("E5", SETTINGS) in readme
    for f in files:
        (out / f).unlink()
    assert figures.write_figures(out) == files and all((out / f).exists() for f in files)            # drawn again from the csv
    # a settings table without the known group, or without any real vector, gives no figure of it
    settings = pd.read_csv(out / entry_file("E5", SETTINGS))
    assert not figures.plot_layer_curves(settings[settings["group"] != "known"], "m", "known", tmp_dir / "none.png")
    assert not figures.plot_layer_curves(settings[settings["kind"] != "real"], "m", "known", tmp_dir / "none.png")
    assert not (tmp_dir / "none.png").exists()


def test_a_run_without_e5_or_without_the_intervals(tmp_dir):
    run = tmp_dir / "other"
    run.mkdir()
    (run / "a1.csv").write_text("bin,n\nall,1\n", encoding="utf-8")
    assert figures.write_figures(run) == [] and not (run / "figures").exists()
    old = tmp_dir / "old"
    old.mkdir()
    (old / entry_file("E5")).write_text("group\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="layer curves read"):
        figures.write_figures(old)
    pd.DataFrame(columns=["group", "metric", "setting_id", "effect"]).to_csv(old / entry_file("E5", SETTINGS), index=False)
    with pytest.raises(ValueError, match="lacks \\['run', 'ci_low', 'ci_high'\\]"):
        figures.write_figures(old)


def test_the_layer_curves_are_readable_where_they_are_shown(tmp_dir, monkeypatch):
    """rules/figures.md: every text >= 11 pt at the size the figure is shown. The canvas is drawn at SHOWN_WIDTH, the
    width it takes on a 10 in slide, so every visible text of the drawn figure, scaled to that width, must be >= 11 pt
    (review of 2026-10-27, AC-6a and R5: the 15 in canvas shown 9.6 in wide made the ticks 6.7-8.3 pt)."""
    from matplotlib.text import Text

    drawn = {}
    monkeypatch.setattr(figures.plots, "save", lambda fig, path: drawn.setdefault("fig", fig))
    settings = pd.read_csv(_run(tmp_dir) / entry_file("E5", SETTINGS))
    assert figures.plot_layer_curves(settings, "m", "known", tmp_dir / "x.png")
    fig = drawn["fig"]
    sizes = [t.get_fontsize() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    assert len(sizes) > 10 and min(sizes) * figures.SHOWN_WIDTH / fig.get_figwidth() >= 11
