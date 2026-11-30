"""figures.py: the figures that compare a setting with greedy (pooled, best) draw the paired differences of
contrasts.csv (mean, low and high end) of their own way and of each row's metric, not each setting's own interval,
draw no greedy series of their own, and draw greedy as a dashed line at 0 in every panel."""

import numpy as np
import pandas as pd
import pytest

from gen_select.evaluate import figures
from gen_select.evaluate.estimators import ANSWER, BEST, POOLED

BINS = ["0-2", "3-4"]
SETTINGS = {"bins": BINS, "groups": {"cold": BINS}, "figure_ks": [1, 3]}
ROWS = ("n_names", "m", "hr2")                                    # the rows of figures 1 and 2, top to bottom
WAY_BASE = {ANSWER: 0.0, POOLED: 100.0, BEST: 200.0}
METRIC_BASE = {"n_names": 10.0, "m": 20.0, "hr2": 30.0}


def _mean(way, k, metric, i):
    """A distinct value for every (way, k, metric, bin), so reading the wrong one shows."""
    return WAY_BASE[way] + METRIC_BASE[metric] + (k or 0) + 0.01 * (i + 1)


def _contrasts():
    rows = []
    for way, ks in ((ANSWER, [None]), (POOLED, [1, 3]), (BEST, [1, 3])):
        for k in ks:
            for i, b in enumerate(BINS):
                for metric in ROWS:
                    mean = _mean(way, k, metric, i)
                    rows.append({"setting": "S0.7", "temperature": 0.7, "way": way, "k": k, "group": b, "metric": metric,
                                 "n_papers": 5, "mean": mean, "ci_low": mean - 0.25, "ci_high": mean + 0.5})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("way, what", [(POOLED, "(b) pooled"), (BEST, "(c) best")])
def test_pooled_and_best_draw_the_paired_differences(tmp_path, monkeypatch, way, what):
    drawn, axes = [], []
    real_line = figures._line

    def record(ax, part, x, colour, marker, label, *a, **kw):
        if ax not in axes:
            axes.append(ax)
        drawn.append((axes.index(ax), label, *(part[c].round(6).tolist() for c in ("mean", "ci_low", "ci_high"))))
        return real_line(ax, part, x, colour, marker, label, *a, **kw)

    monkeypatch.setattr(figures, "_line", record)
    figures._style()
    figures._bin_grid(_contrasts(), SETTINGS, way, tmp_path / "fig.png", what)
    assert (tmp_path / "fig.png").exists()
    assert len(axes) == len(ROWS)                                 # one column (one setting), one panel per metric
    assert not any("greedy" in label for _, label, *_ in drawn)
    for r, metric in enumerate(ROWS):
        got = {label: values for row, label, *values in drawn if row == r}
        assert set(got) == {"(a) one sampled answer, mean", f"{what}, k = 1", f"{what}, k = 3"}
        for label, way_k in (("(a) one sampled answer, mean", (ANSWER, None)), (f"{what}, k = 3", (way, 3))):
            mean = [round(_mean(*way_k, metric, i), 6) for i in range(len(BINS))]
            assert got[label] == [mean, [round(m - 0.25, 6) for m in mean], [round(m + 0.5, 6) for m in mean]]
            drawn_bars = {(round(float(seg[0][1]), 6), round(float(seg[1][1]), 6))
                          for coll in axes[r].collections for seg in coll.get_segments()}
            assert {(round(m - 0.25, 6), round(m + 0.5, 6)) for m in mean} <= drawn_bars   # the bars on the figure
        zero = [ln for ln in axes[r].get_lines() if ln.get_label() == "greedy (one answer) = 0"]
        assert len(zero) == 1 and np.all(np.asarray(zero[0].get_ydata(), float) == 0) and zero[0].get_linestyle() == "--"
