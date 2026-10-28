"""What an evaluate run (Step 4) leaves: its file names and their columns.

tests.csv holds every comparison (a real +v setting against the baseline, against each control and
against its own -v, per group, variant and metric; its rank among the controls of its own cell, which
the ``cell`` column names); groups.csv and bins.csv the metric means per condition; papers.csv the
per-paper values and effects, with the paper's author block (the unit the bootstrap resamples);
known_minus_unknown.csv the effect on the known papers minus the effect on the unknown papers per setting and metric (overall,
matched within citation bins, and per bin); bin_intervals.csv the metric means per citation bin with their
bootstrap intervals, for every condition and, per real +v setting, the mean of the controls of its own cell
(the condition ``<setting id>:controls``, the curves of figures/); rescues.csv the papers a condition rescues
(M from 0 to above 0) and loses, the rescued counted by the best match level of their names. The metrics are
the answer panel (its strict variant included) plus the chance-corrected M. A proxy check
(proxy.py) adds proxy.csv (per kept setting: the fast score's effect and rank against the generation
deltas) and proxy_rule.json (the correlations and the pre-registered rule's outcome, strict JSON: a
correlation that cannot be computed is null, never NaN).

The pre-registration of the test (docs/discussions/caa/prereg.md) is read by common/prereg.load_prereg: the steer
stage needs it too, and a step never imports a later stage. No loader of these tables yet: no stage reads an evaluate
run (the pipeline tests read the files themselves).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ...authorship.metrics.panel import PANEL_METRICS
from ...common.plots import FIGURES_DIR
from ..label.results import KNOWN, UNKNOWN
from .stats import bootstrap_ci   # noqa: F401 - the one bootstrap of the project; analysis E5 reads it through here (a stage reads another only through its results.py)

STAGE = "evaluate"

# The tables' names. GROUP_TABLE_* and PAPER_TABLE_* are named apart from authorship/papers.PAPERS_FILE and
# PAPER_COLUMNS (the dataset's papers_9108.csv), label/results.GROUP_COLUMNS (the label columns a split may take
# its groups from) and filter/results.GROUPS_FILE (its per-paper groups): the same name meant another thing.
TESTS_FILE = "tests.csv"
GROUP_TABLE_FILE = "groups.csv"
BINS_FILE = "bins.csv"
PAPER_TABLE_FILE = "papers.csv"
DIFFERENCE_FILE = f"{KNOWN}_minus_{UNKNOWN}.csv"   # the plan's "target gain minus control gain"
BIN_INTERVALS_FILE = "bin_intervals.csv"
RESCUES_FILE = "rescues.csv"
# FIGURES_DIR (common/plots, every run's figures folder) is imported above: here the bin curves with error bars (figures.py)
PROXY_FILE = "proxy.csv"
PROXY_RULE_FILE = "proxy_rule.json"

VARIANTS = ("all", "no_leak")           # every paper, or without the test papers that share an author key with a build paper
ALL, NO_LEAK = VARIANTS
BASELINE_COMPARISON = "baseline"        # the value of ``comparison`` for the test against the baseline
GROUP_ALL = "all"                       # the group label of every paper together (the pooled "push every paper, no oracle" result)
BIN_ALL = "all"                         # known_minus_unknown.csv -> bin: the rows over every citation bin
# The condition "<setting id>:controls" of a real +v setting (bin_intervals.csv, the figures): per paper the mean over the
# controls of the setting's own cell (the set tests.csv ranks it against) of their value; its kind is CONTROLS.
CONTROLS_SUFFIX = ":controls"
CONTROLS = "controls"
MATCH_LEVELS = (1, 2, 3, 4)             # the match levels a rescued paper's best pair can have (metrics/README.md: L1 exact ... L4)

M_CHANCE = "m_chance"                   # this stage's own metric: M minus its mean against the null teams (chance.py)
METRIC_COLUMNS = (*PANEL_METRICS, M_CHANCE)   # the panel's measures (authorship/metrics/panel.py) plus m_chance
EFFECT_COLUMNS = tuple(f"d_{m}" for m in METRIC_COLUMNS)
SHARE_COLUMNS = ("refusal_share", "preamble_share", "cut_off_share")
CONDITION = ("run", "setting_id", "kind")
FULL_NAME = "full_name"                 # the subgroup "<group>:full_name": papers whose first author is stored with a full first name

TEST_COLUMNS = ("run", "setting_id", "cell", "group", "variant", "metric", "comparison", "n", "n_blocks", "statistic", "p", "ci_low",
                "ci_high", "rank", "n_controls", "share_helped", "share_hurt")
GROUP_TABLE_COLUMNS = (*CONDITION, "group", "variant", "n", *METRIC_COLUMNS, *SHARE_COLUMNS)
BIN_COLUMNS = (*CONDITION, "group", "variant", "bin", "n", *METRIC_COLUMNS)
PAPER_TABLE_COLUMNS = ("run", "paper_id", "setting_id", "kind", "sign", "group", "citation_bin", "part", "block_id",
                       "recall_level", "mc_team_outcome", "first_author_full_name", "leaks", "parse_class", *METRIC_COLUMNS,
                       *EFFECT_COLUMNS)
DIFFERENCE_COLUMNS = ("run", "setting_id", "cell", "variant", "metric", "bin", "bin_matched", f"n_{KNOWN}", f"n_{UNKNOWN}", "n_blocks",
                      f"effect_{KNOWN}", f"effect_{UNKNOWN}", "difference", "ci_low", "ci_high")
BIN_INTERVAL_COLUMNS = (*CONDITION, "group", "variant", "bin", "metric", "n", "mean", "ci_low", "ci_high")
RESCUE_LEVEL_COLUMNS = tuple(f"rescued_L{level}" for level in MATCH_LEVELS)
RESCUE_COLUMNS = (*CONDITION, "group", "variant", "n", "n_rescued", "n_lost", "net_m", *RESCUE_LEVEL_COLUMNS)
PROXY_DELTAS = ("d_info", "d_h", "d_n_names", "d_fa1", "d_first_is_any_true")      # the generation deltas the proxy is held against
PROXY_COLUMNS = ("run", "score_run", "setting_id", "kind", "band", "rank", "s2_effect", "s2_z_cell", "n_papers", *PROXY_DELTAS)
# The rule is read on the z ranking (``_z``: it decides, as the screens rank by z within the cell) and, next to it,
# on the raw S2 effect (``_effect``: reported only); plan v3 section 7, user 2026-10-14 (audit STE-F2).
PROXY_RULE_KEYS = ("rule", "n_settings", "n_real", "spread", "top_by_delta",
                   "spearman_z", "top_by_s2_z", "top_condition_z", "correlation_ok_z",
                   "spearman_effect", "top_by_s2_effect", "top_condition_effect", "correlation_ok_effect",
                   "s2_is_selector", "selector", "reason", "line")
# Every column this stage writes, per file (checked against README.md by tests/test_architecture.py).
WRITTEN_COLUMNS = {TESTS_FILE: TEST_COLUMNS, GROUP_TABLE_FILE: GROUP_TABLE_COLUMNS, BINS_FILE: BIN_COLUMNS,
                   PAPER_TABLE_FILE: PAPER_TABLE_COLUMNS, DIFFERENCE_FILE: DIFFERENCE_COLUMNS, PROXY_FILE: PROXY_COLUMNS,
                   PROXY_RULE_FILE: PROXY_RULE_KEYS, BIN_INTERVALS_FILE: BIN_INTERVAL_COLUMNS, RESCUES_FILE: RESCUE_COLUMNS}


def controls_mean(values: pd.DataFrame, paper_of) -> pd.DataFrame:
    """The one rule of a ``<...>:controls`` condition (CONTROLS_SUFFIX): per paper, the mean over its control rows of
    every column of ``values`` (one row per control answer, numeric or coerced to it; a NaN left out of its mean),
    ``paper_of`` = the paper of each row. intervals.controls_condition (the controls of a real +v setting's cell) and
    analysis E5 (the controls of a finished cell) both read it, so the controls' curve means the same in both."""
    return values.apply(pd.to_numeric, errors="coerce").groupby(paper_of, sort=False).mean()


def bins_figure_name(metric: str, group: str, setting_id: str, run: str | None = None) -> str:
    """``bins_<metric>_<group>_<setting id>.png``: the curve over citation bins of one metric and group, the setting
    against the baseline and the controls of its cell, in the run's FIGURES_DIR; ``run`` (when the evaluate run read
    several steer runs): ``bins_<metric>_<group>_<steer run id>_<setting id>.png``."""
    return f"bins_{metric}_{group}_{Path(run).name + '_' if run else ''}{setting_id}.png"
