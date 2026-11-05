"""The figures of an analysis run (elm.stages.analysis.figures): the layer curves of an E5 run drawn from its own
e5_settings.csv (the toy run of test_steer_partial.py), nothing for a run without E5, a refusal for a look without the
intervals."""

import pandas as pd
import pytest

from elm.stages.analysis import figures
from elm.stages.analysis.results import E7_FIGURES, RECALL, SETTINGS, entry_file, layer_curves_name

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


def test_an_e7_run_gets_its_two_cosine_figures(tmp_dir):
    """Toy e7.csv (two bins, two groups, 4 layers) and e7_recall.csv (two subsets, three positions, the mean and pca
    vectors): both PNGs drawn, README stamped; a run with only one of the tables gets that figure alone."""
    layers = range(4)
    bins = [{"vectors_run": "v", "diffs_run": "v", "subset_kind": k, "subset": s, "n": 3, "n_papers": 8, "layer": L, "cosine_leave_out": 0.5 + 0.1 * L,
             "cosine_all": 0.9, "null_mean": 0.6, "null_low": 0.4, "null_high": 0.8, "n_null": 10}
            for k, s in (("bin", "0-2"), ("bin", "4097+"), ("group", "known"), ("group", "notsure")) for L in layers]
    recall = [{"recall_states_run": "r", "vectors_run": "v", "vector": v, "subset": s, "read_at": p, "layer": L, "n_true": 2, "n_made_up": 2,
               "cosine": 0.1 * L, "null_mean": 0.0, "null_low": -0.2, "null_high": 0.2, "n_null": 10, "direction_norm": 1.0, "natural_norm": 1.0}
              for v in ("mean", "pca") for s in ("all", "pos2plus") for p in ("before", "first", "last") for L in layers]
    run = tmp_dir / "e7"
    run.mkdir()
    pd.DataFrame(bins).to_csv(run / entry_file("E7"), index=False)
    pd.DataFrame(recall).to_csv(run / entry_file("E7", RECALL), index=False)
    files = [f"figures/{E7_FIGURES['bins']}", f"figures/{E7_FIGURES['recall']}"]
    assert figures.write_figures(run) == files
    assert all((run / f).read_bytes()[:8] == PNG and (run / f).stat().st_size > 10_000 for f in files)
    readme = (run / "figures" / "README.md").read_text(encoding="utf-8")
    assert all(f"- `{f}`" in readme for f in files) and "random-subset null" in readme and "shuffled-label null" in readme
    only = tmp_dir / "bins_only"
    only.mkdir()
    pd.DataFrame(bins).to_csv(only / entry_file("E7"), index=False)
    assert figures.write_figures(only) == files[:1]
    assert not figures.plot_recall_cosines(pd.DataFrame(recall), tmp_dir / "none.png", vector="median") and not (tmp_dir / "none.png").exists()


def test_the_e7_figures_are_readable_where_they_are_shown(tmp_dir, monkeypatch):
    from matplotlib.text import Text

    drawn = []
    monkeypatch.setattr(figures.plots, "save", lambda fig, path: drawn.append(fig))
    rows = [{"vectors_run": "v", "diffs_run": "v", "subset_kind": "bin", "subset": s, "n": 3, "n_papers": 8, "layer": L, "cosine_leave_out": 0.5,
             "cosine_all": 0.9, "null_mean": 0.6, "null_low": 0.4, "null_high": 0.8, "n_null": 10} for s in ("0-2", "3-4") for L in range(3)]
    assert figures.plot_bin_cosines(pd.DataFrame(rows), tmp_dir / "x.png")
    recall = [{"recall_states_run": "r", "vectors_run": "v", "vector": "mean", "subset": s, "read_at": p, "layer": L, "n_true": 2, "n_made_up": 2,
               "cosine": 0.1, "null_mean": 0.0, "null_low": -0.2, "null_high": 0.2, "n_null": 10, "direction_norm": 1.0, "natural_norm": 1.0}
              for s in ("all", "pos2plus") for p in ("before", "first", "last") for L in range(3)]
    assert figures.plot_recall_cosines(pd.DataFrame(recall), tmp_dir / "y.png")
    for fig in drawn:
        sizes = [t.get_fontsize() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
        assert len(sizes) > 5 and min(sizes) * figures.SHOWN_WIDTH / fig.get_figwidth() >= 11
