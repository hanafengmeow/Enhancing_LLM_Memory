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
    figures.plot_bin_curves(_intervals().iloc[:0], V, "m", "known", tmp_dir / "empty.png")                  # no rows: still a figure
    assert (tmp_dir / "empty.png").exists()


def test_write_figures_reads_the_csv_of_the_run_folder(tmp_dir):
    run = tmp_dir / "run"
    run.mkdir()
    assert figures.write_figures(run) == [] and not (run / "figures").exists()                      # no table: nothing drawn
    _intervals(("known", "recalled")).to_csv(run / BIN_INTERVALS_FILE, index=False)
    written = figures.write_figures(run)
    assert written == [f"figures/bins_m_known_{V}.png", f"figures/bins_info_known_{V}.png", f"figures/bins_m_recalled_{V}.png"]
    assert all((run / f).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" for f in written)
    readme = (run / "figures" / "README.md").read_text(encoding="utf-8")
    assert "Code commit that drew them" in readme and f"- `figures/bins_m_recalled_{V}.png`" in readme and BIN_INTERVALS_FILE in readme
    assert figures.write_figures(run) == written                                                   # drawn again: the same files
