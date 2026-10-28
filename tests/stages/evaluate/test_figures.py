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


def _steer_run(folder, vectors=None, grid=None):
    vectors = [vectors] if vectors is not None and not isinstance(vectors, list) else vectors
    """A toy steer run folder: grid.json with V at layer 4, alpha 0.1544; with ``vectors`` (a toy vectors run folder)
    a run.json naming it and the reference vector c1/mean."""
    import json

    folder.mkdir(parents=True)
    (folder / "grid.json").write_text(json.dumps(grid if grid is not None else [{"setting_id": V, "kind": "real", "method": "c1",
                                      "aggregation": "mean", "seed": 0, "layer": 4, "alpha": 0.1544, "position": "p1_and_generated", "sign": 1}]),
                                      encoding="utf-8")
    if vectors is not None:
        (folder / "run.json").write_text(json.dumps({"run_id": folder.name, "step": "steer", "settings": {
            "vectors_runs": [str(v) for v in vectors], "defaults": {"alpha_reference": {"method": "c1", "aggregation": "mean"}}}}), encoding="utf-8")
    return folder


def _vectors_run(folder, natural=0.0386, typical=0.5, method="c1"):
    """A toy vectors run: the c1 mean vector's natural norm and the typical norm at layer 4 (0.0386 / 0.5 = 0.0772, so
    alpha 0.1544 is 2x the natural norm)."""
    import json

    folder.mkdir(parents=True)
    (folder / "run.json").write_text(json.dumps({"run_id": folder.name, "step": "vectors", "settings": {"method": method}}), encoding="utf-8")
    pd.DataFrame([{"file": "vectors_mean.pt", "method": method, "aggregation": "mean", "kind": "real", "seed": 0, "layer": 4,
                   "natural_norm": natural}]).to_csv(folder / "manifest.csv", index=False)
    pd.DataFrame([{"layer": 4, "typical_norm": typical}]).to_csv(folder / "typical_norm.csv", index=False)
    return folder


def test_the_setting_is_named_in_words_from_its_steer_runs_grid(tmp_dir, monkeypatch):
    """rules/figures.md (review of 2026-10-27, AC-6b and N1): no setting id on a figure, the strength as a multiple of
    the natural norm, the share of the hidden-state norm in the caption. With the steer run's grid.json and its vectors
    run here: "mean vector, layer 4, 2x natural norm"; with the grid alone: the share; without the grid: the id,
    recorded in figures/README.md."""
    steer = _steer_run(tmp_dir / "steer_run", vectors=_vectors_run(tmp_dir / "vectors_run"))
    named = figures.setting_words(str(steer), V)
    assert named.label == "mean vector, layer 4, 2x natural norm" and named.share == 0.1544 and not named.by_id
    grid_only = _steer_run(tmp_dir / "grid_only")
    assert figures.setting_words(str(grid_only), V).label == "mean vector, layer 4, push 15.4% of the hidden-state norm"
    assert figures.setting_words(str(tmp_dir / "nowhere"), V) == (V, None, True, None)
    drawn = []
    monkeypatch.setattr(figures.plots, "save", lambda fig, path: drawn.append(fig))
    run = tmp_dir / "run"
    run.mkdir()
    _intervals().assign(run=str(steer)).to_csv(run / BIN_INTERVALS_FILE, index=False)
    figures.write_figures(run)
    ax = drawn[0].axes[0]
    texts = [ax.get_title(), *(t.get_text() for t in ax.get_legend().get_texts())]
    assert named.label in ax.get_title() and named.label in texts and not any(V in t for t in texts)
    readme = (run / "figures" / "README.md").read_text(encoding="utf-8")
    assert "mean vector, layer 4, 2x natural norm = a push of 15.4% of the hidden-state norm" in readme
    other = tmp_dir / "other"
    other.mkdir()
    _intervals().to_csv(other / BIN_INTERVALS_FILE, index=False)                # run steer/x: no grid.json here
    figures.write_figures(other)
    assert f"Named by its id, the steer run's grid.json not being here: steer/x: {V}." in (other / "figures" / "README.md").read_text(encoding="utf-8")


def test_a_grid_that_does_not_fit_is_refused_not_named_by_id(tmp_dir):
    """Review of 2026-10-27, N2: a present grid.json without the setting raises, and so does an unreadable one (only a
    missing grid.json falls back to the id)."""
    import json

    import pytest

    lacking = _steer_run(tmp_dir / "lacking", grid=[])
    with pytest.raises(ValueError, match="is not a setting of"):
        figures.setting_words(str(lacking), V)
    broken = _steer_run(tmp_dir / "broken")
    (broken / "grid.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        figures.setting_words(str(broken), V)


def test_two_runs_sharing_a_setting_are_told_apart_in_the_title(tmp_dir, monkeypatch):
    """Review of 2026-10-27, N5: two steer runs with the same setting give two figures whose titles name the run."""
    drawn = []
    monkeypatch.setattr(figures.plots, "save", lambda fig, path: drawn.append(fig.axes[0].get_title()))
    run = tmp_dir / "run"
    run.mkdir()
    pd.concat([_intervals(), _intervals().assign(run="steer/y")], ignore_index=True).to_csv(run / BIN_INTERVALS_FILE, index=False)
    figures.write_figures(run)
    assert len(drawn) == 2 and drawn[0].endswith("(x)") and drawn[1].endswith("(y)")


def test_the_multiple_comes_from_the_reference_methods_vectors_run_and_its_absence_is_recorded(tmp_dir):
    """Review of 2026-10-27, NEW-2: with two vectors runs (methods c2 and c1) the multiple is read from the run whose
    vectors are of the reference method c1, as the steer stage chooses it (c2's norms would give 1x); NEW-1: with the
    run card but not the vectors run the label keeps the share and figures/README.md says the multiple is not known and
    why, instead of a line naming the share twice."""
    other = _vectors_run(tmp_dir / "vectors_c2", natural=0.1544, method="c2")
    steer = _steer_run(tmp_dir / "steer_run", vectors=[other, _vectors_run(tmp_dir / "vectors_c1")])
    assert figures.setting_words(str(steer), V).label == "mean vector, layer 4, 2x natural norm"
    lone = _steer_run(tmp_dir / "lone", vectors=[tmp_dir / "not_fetched"])
    named = figures.setting_words(str(lone), V)
    assert named.label == "mean vector, layer 4, push 15.4% of the hidden-state norm" and "no vectors run of method c1" in named.no_multiple
    run = tmp_dir / "run"
    run.mkdir()
    _intervals().assign(run=str(lone)).to_csv(run / BIN_INTERVALS_FILE, index=False)
    figures.write_figures(run)
    readme = (run / "figures" / "README.md").read_text(encoding="utf-8")
    assert "the multiple of the natural norm is not known (no vectors run of method c1" in readme and "= a push of" not in readme
