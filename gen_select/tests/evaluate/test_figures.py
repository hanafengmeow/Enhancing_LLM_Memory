"""figures.py: the figures that compare a setting with greedy (pooled, best) draw the paired differences of
contrasts.csv, not each setting's own interval, and draw no greedy series of their own (greedy is the line at 0)."""

import pandas as pd

from gen_select.evaluate import figures
from gen_select.evaluate.estimators import ANSWER, BEST, POOLED

BINS = ["0-2", "3-4"]
SETTINGS = {"bins": BINS, "groups": {"cold": BINS}, "figure_ks": [1, 3]}


def _contrasts():
    rows = []
    for way, ks in ((ANSWER, [None]), (POOLED, [1, 3]), (BEST, [1, 3])):
        for k in ks:
            for i, b in enumerate(BINS):
                for metric in ("n_names", "m", "hr2"):
                    mean = 0.1 * (i + 1) + (k or 0)
                    rows.append({"setting": "S0.7", "temperature": 0.7, "way": way, "k": k, "group": b, "metric": metric,
                                 "n_papers": 5, "mean": mean, "ci_low": mean - 0.05, "ci_high": mean + 0.05})
    return pd.DataFrame(rows)


def test_pooled_and_best_draw_the_paired_differences(tmp_path, monkeypatch):
    drawn = []
    real_line = figures._line
    monkeypatch.setattr(figures, "_line", lambda ax, part, x, colour, marker, label, *a, **kw: (
        drawn.append((label, part["mean"].round(6).tolist(), part["ci_low"].round(6).tolist())),
        real_line(ax, part, x, colour, marker, label, *a, **kw)))
    figures._style()
    figures._bin_grid(_contrasts(), SETTINGS, POOLED, tmp_path / "pooled.png", "(b) pooled")
    assert (tmp_path / "pooled.png").exists()
    labels = [label for label, _, _ in drawn]
    assert not any("greedy" in label for label in labels)
    assert set(labels) == {"(a) one sampled answer, mean", "(b) pooled, k = 1", "(b) pooled, k = 3"}
    by_label = {label: (mean, low) for label, mean, low in drawn}
    assert by_label["(b) pooled, k = 3"] == ([3.1, 3.2], [3.05, 3.15])
    assert by_label["(a) one sampled answer, mean"] == ([0.1, 0.2], [0.05, 0.15])
