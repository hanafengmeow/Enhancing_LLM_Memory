"""The curves over citation bins with error bars (bin_intervals.csv, the input of report.py's figures): for every
condition, group and citation bin, the mean of every metric with its percentile bootstrap interval over author
blocks (stats.bootstrap_ci, the same resampling as tests.csv). The conditions are the run's settings and the baseline
plus, for every real +v setting, ``<setting id>:controls`` (``controls_condition``): per paper the mean over the
controls of the setting's own cell (tables.cell_controls, the set tests.csv ranks it against), so a curve shows at
once what the push did and what a random direction of the same norm at the same place did. Columns: results.py
BIN_INTERVAL_COLUMNS, explained in README.md.
"""

from __future__ import annotations

import math

import pandas as pd

from ...authorship.papers import bins_in_order
from ..steer.results import CONTROL_KINDS, PLUS
from ..vectors.results import REAL
from .results import BIN_INTERVAL_COLUMNS, CONTROLS, CONTROLS_SUFFIX, EFFECT_COLUMNS, METRIC_COLUMNS
from .stats import bootstrap_ci
from .tables import cell_controls, with_groups


def controls_condition(papers: pd.DataFrame, cells: dict[str, str] | None = None, own: dict[str, set[str]] | None = None) -> pd.DataFrame:
    """Per-paper rows (the columns of ``papers``) of the condition ``<setting id>:controls`` of every real +v setting of
    every run: for each paper, the mean over the controls of the setting's own cell (``cell_controls``: the set
    tests.csv ranks it against) of their value of every metric and effect, the paper's labels as they are, kind
    CONTROLS. A setting whose cell holds no control gets no rows."""
    out, cells, own = [], cells or {}, own or {}
    for run, by_run in papers.groupby("run", sort=False):
        controls = sorted(by_run[by_run["kind"].isin(CONTROL_KINDS)]["setting_id"].unique())
        plus = by_run[(by_run["kind"] == REAL) & (pd.to_numeric(by_run["sign"], errors="coerce") == PLUS)]
        for sid in sorted(plus["setting_id"].unique()):
            rows = by_run[by_run["setting_id"].isin(cell_controls(controls, sid, cells, own))]
            if rows.empty:
                continue
            values = [*METRIC_COLUMNS, *EFFECT_COLUMNS]
            mean = rows[values].apply(pd.to_numeric, errors="coerce").groupby(rows["paper_id"], sort=False).mean()
            first = rows.drop_duplicates("paper_id").set_index("paper_id").drop(columns=values).loc[mean.index]
            out.append(first.join(mean).reset_index().assign(setting_id=f"{sid}{CONTROLS_SUFFIX}", kind=CONTROLS, sign=math.nan,
                                                              parse_class=None))
    return pd.concat(out, ignore_index=True)[list(papers.columns)] if out else papers.iloc[:0]


def bin_intervals_table(papers: pd.DataFrame, variant: str, n_boot: int, seed: int, level: float,
                        cells: dict[str, str] | None = None, own: dict[str, set[str]] | None = None) -> pd.DataFrame:
    """bin_intervals.csv (BIN_INTERVAL_COLUMNS): for every condition of the run (its settings, the baseline, and
    ``controls_condition``'s ``<setting id>:controls``), the groups of bins.csv (no ``:`` subgroups), every citation bin
    in order and every metric: the papers with a value, their mean and its percentile bootstrap interval at ``level``
    over author-block resamples (stats.bootstrap_ci, as tests.csv's), so the curves over citations carry error bars."""
    rows = []
    df = with_groups(pd.concat([papers, controls_condition(papers, cells, own)], ignore_index=True), variant)
    df = df[~df["group_label"].str.contains(":", na=False)]
    for (run, sid, kind, g), part in df.groupby(["run", "setting_id", "kind", "group_label"], sort=False):
        for b in bins_in_order(part["citation_bin"]):
            sub = part[part["citation_bin"] == b]
            for m in METRIC_COLUMNS:
                x = pd.to_numeric(sub[m], errors="coerce")
                lo, hi = bootstrap_ci(x, n_boot, seed, level, blocks=sub["block_id"])
                rows.append({"run": run, "setting_id": sid, "kind": kind, "group": g, "variant": variant, "bin": b, "metric": m,
                             "n": int(x.notna().sum()), "mean": x.mean(), "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows, columns=list(BIN_INTERVAL_COLUMNS))
