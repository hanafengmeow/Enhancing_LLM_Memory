"""The figures of an analysis run (elm.stages.analysis.figures): the layer curves of an E5 run drawn from its own
e5_settings.csv (the toy run of test_steer_partial.py), nothing for a run without E5, a refusal for a look without the
intervals."""

import numpy as np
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


SUBSETS = (("bin", "0-2"), ("bin", "4097+"), ("group", "known"), ("group", "notsure"))


def _e7_tables(layers=range(4)):
    """Toy tables whose values depend on the layer and the subset: cosine 0.5 + 0.1 L + 0.01 i (i the subset's index) for the
    bins table, its null 0.4 + 0.001 L + 0.01 i to 0.8 + 0.001 L + 0.01 i (mean 0.6 + 0.001 L + 0.01 i); for the recall
    table cosine 0.1 L (+0.05 at position 2+, +0.2 at the last token), 2 true and 3 invented names."""
    bins = [{"vectors_run": "v", "diffs_run": "v", "subset_kind": k, "subset": sub, "n": 3, "n_papers": 8, "layer": L,
             "cosine_leave_out": round(0.5 + 0.1 * L + 0.01 * i, 4), "cosine_all": 0.9, "null_mean": round(0.6 + 0.001 * L + 0.01 * i, 4),
             "null_low": toy_null_low(i, L), "null_high": round(0.8 + 0.001 * L + 0.01 * i, 4), "n_null": 10}
            for i, (k, sub) in enumerate(SUBSETS) for L in layers]
    recall = [{"recall_states_run": "r", "vectors_run": "v", "vector": v, "subset": sub, "read_at": pos, "layer": L, "n_true": 2, "n_made_up": 3,
               "cosine": round(0.1 * L + (0.05 if sub == "pos2plus" else 0) + (0.2 if pos == "last" else 0) + (0.3 if v == "pca" else 0), 4),
               "null_mean": 0.0, "null_low": -0.2 - 0.01 * L, "null_high": 0.2 + 0.01 * L, "n_null": 10, "direction_norm": 1.0, "natural_norm": 1.0}
              for v in ("mean", "pca") for sub in ("all", "pos2plus") for pos in ("before", "first", "last") for L in layers]
    return pd.DataFrame(bins), pd.DataFrame(recall)


def toy_null_low(i: int, L: int) -> float:
    """The toy null's 2.5% quantile: 0.4 + 0.001 L + 0.01 i, except the last subset at odd layers, whose cosine lies 0.002
    below it (so a caption's "bars below their own null" count and gap are tested)."""
    if i == 3 and L % 2 == 1:
        return round(0.5 + 0.1 * L + 0.01 * i + 0.002, 4)
    return round(0.4 + 0.001 * L + 0.01 * i, 4)


def _lines(ax) -> dict:
    """{label: y values} of the labelled lines of an axis (the legend's view of what is drawn)."""
    return {l.get_label(): [round(float(y), 4) for y in l.get_ydata()] for l in ax.get_lines() if not l.get_label().startswith("_")}


def test_an_e7_run_gets_its_two_cosine_figures(tmp_dir):
    """Toy e7.csv (two bins, two groups, 4 layers) and e7_recall.csv: both PNGs drawn, README stamped with the counts; a run
    with only one of the tables gets that figure alone; the mean vector is drawn, not another."""
    bins, recall = _e7_tables()
    run = tmp_dir / "e7"
    run.mkdir()
    bins.to_csv(run / entry_file("E7"), index=False)
    recall.to_csv(run / entry_file("E7", RECALL), index=False)
    files = [f"figures/{E7_FIGURES['bins']}", f"figures/{E7_FIGURES['recall']}"]
    assert figures.write_figures(run) == files
    assert all((run / f).read_bytes()[:8] == PNG and (run / f).stat().st_size > 10_000 for f in files)
    readme = (run / "figures" / "README.md").read_text(encoding="utf-8")
    assert all(f"- `{f}`" in readme for f in files) and "8 build papers" in readme and "2 true and 3 invented names" in readme
    assert "contrastive activation addition" in readme and "recall-states run" in readme
    # both zoom layers map to layer 3 of the toy; there the last subset lies 0.002 below its own null; the recall reading counts the
    # mean vector's cells outside their null (the pca rows, 0.3 higher, would give other numbers)
    assert "Reading: at those layers every subset's cosine with the rest is 0.800-0.830, and 1 of the 4 (subset, layer) bars lie below their own null's 2.5% quantile, by at most 0.002." in readme
    m = recall[recall["vector"] == "mean"]
    outside = int(((m["cosine"] > m["null_high"]) | (m["cosine"] < m["null_low"])).sum())
    assert 0 < outside < len(m) and f"Reading: with the mean vector the cosine stays between 0.00 and 0.55 over every layer, read position and subset, outside its own shuffled null in {outside} of {len(m)} cells." in readme
    only = tmp_dir / "bins_only"
    only.mkdir()
    bins.to_csv(only / entry_file("E7"), index=False)
    assert figures.write_figures(only) == files[:1]
    assert not figures.plot_recall_cosines(recall, tmp_dir / "none.png", vector="median") and not (tmp_dir / "none.png").exists()


def test_the_bins_figure_draws_every_subset_and_its_own_null(tmp_dir, monkeypatch):
    """Upper row: one line per bin (left) and per group (right) with exactly the table's cosine_leave_out by layer (x = the
    layers), in the table's order; lower row: at layers 24 and 48 (present in a 50-layer toy) one bar per subset at that
    layer's cosine, a grey segment from that layer's own null_low to null_high and a tick at its null_mean (another layer's
    null, or an envelope over the subsets, would give other numbers)."""
    drawn = []
    monkeypatch.setattr(figures.plots, "save", lambda fig, path: drawn.append(fig))
    bins, _ = _e7_tables(layers=range(50))
    assert figures.plot_bin_cosines(bins, tmp_dir / "x.png")
    (top_bins, top_groups), bars = [list(row) for row in np.array(drawn[0].axes).reshape(2, 2)]
    expect = lambda sub, L: round(0.5 + 0.1 * L + 0.01 * [s for _, s in SUBSETS].index(sub), 4)
    assert _lines(top_bins) == {sub: [expect(sub, L) for L in range(50)] for sub in ("0-2", "4097+")}
    assert _lines(top_groups) == {sub: [expect(sub, L) for L in range(50)] for sub in ("known", "notsure")}
    assert [l.get_xdata().tolist() for l in top_bins.get_lines() if l.get_label() == "0-2"] == [list(range(50))]
    for ax, L in zip(bars, (24, 48)):
        assert ax.get_title() == f"layer {L}: each subset against its own null"
        assert [round(float(b.get_height()), 4) for b in ax.patches] == [expect(sub, L) for _, sub in SUBSETS]
        segments = [[round(float(y), 4) for y in l.get_ydata()] for l in ax.get_lines() if len(l.get_ydata()) == 2 and l.get_xdata()[0] == l.get_xdata()[1]]
        assert segments == [[toy_null_low(i, L), round(0.8 + 0.001 * L + 0.01 * i, 4)] for i in range(4)]
        ticks = [round(float(l.get_ydata()[0]), 4) for l in ax.get_lines() if len(l.get_ydata()) == 2 and l.get_xdata()[0] != l.get_xdata()[1]]
        assert ticks == [round(0.6 + 0.001 * L + 0.01 * i, 4) for i in range(4)]
        assert {l.get_color() for l in ax.get_lines()} == {figures.plots.CONTROL_GREY} and ax.get_ylim() == figures.ZOOM_YLIM
    assert "the subset's cosine with the rest" in [h.get_label() for h in bars[0].containers]
    assert bars[0].patches[2].get_facecolor() != bars[0].patches[0].get_facecolor()       # a group's bar is not a bin colour


def test_the_recall_figure_draws_each_subset_against_its_own_null(tmp_dir, monkeypatch):
    drawn = []
    monkeypatch.setattr(figures.plots, "save", lambda fig, path: drawn.append(fig))
    _, recall = _e7_tables()
    assert figures.plot_recall_cosines(recall, tmp_dir / "y.png")
    axes = drawn[0].axes
    assert [ax.get_title() for ax in axes] == ["token before the name", "name's first token", "name's last token"]
    for ax, pos in zip(axes, ("before", "first", "last")):
        lines = _lines(ax)
        assert all(l.get_xdata().tolist() == [0, 1, 2, 3] for l in ax.get_lines() if not l.get_label().startswith("_"))   # x = the layers
        bump = 0.2 if pos == "last" else 0
        assert lines["every true and invented name"] == [round(0.1 * L + bump, 4) for L in range(4)]
        assert lines["names at list position 2 or later"] == [round(0.1 * L + 0.05 + bump, 4) for L in range(4)]
        assert lines["shuffled labels (2.5-97.5%), names at list position 2 or later"] == [round(-0.2 - 0.01 * L, 4) for L in range(4)]
        band = ax.collections[0].get_paths()[0].vertices[:, 1]
        assert {round(float(v), 4) for v in band} >= {-0.2, -0.23, 0.2, 0.23}            # every name's own null_low and null_high
        assert all("pca" not in l for l in lines)
    assert figures.plot_recall_cosines(recall[recall["subset"] == "all"], tmp_dir / "z.png")      # a subset E7 left out: drawn without it
    assert set(_lines(drawn[-1].axes[0])) == {"every true and invented name"}


def test_the_e7_figures_are_readable_where_they_are_shown(tmp_dir, monkeypatch):
    from matplotlib.text import Text

    drawn = []
    monkeypatch.setattr(figures.plots, "save", lambda fig, path: drawn.append(fig))
    bins, recall = _e7_tables()
    assert figures.plot_bin_cosines(bins, tmp_dir / "x.png") and figures.plot_recall_cosines(recall, tmp_dir / "y.png")
    for fig in drawn:
        sizes = [t.get_fontsize() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
        assert len(sizes) > 5 and min(sizes) * figures.SHOWN_WIDTH / fig.get_figwidth() >= 11
