"""What an evaluate run (Step 4) leaves: its file names, their columns and the loaders.

tests.csv holds every comparison (a real +v setting against the baseline, against each control and
against its own -v, per group, variant and metric; its rank among the controls of its own cell, which
the ``cell`` column names); groups.csv and bins.csv the metric means per condition; papers.csv the
per-paper values and effects, with the paper's author block (the unit the bootstrap resamples);
known_minus_unknown.csv the effect on the known papers minus the effect on the unknown papers per setting and metric (overall,
matched within citation bins, and per bin). The metrics are the answer panel (its strict variant included)
plus the chance-corrected M. A proxy check
(proxy.py) adds proxy.csv (per kept setting: the fast score's effect and rank against the generation
deltas) and proxy_rule.json (the correlations and the pre-registered rule's outcome, strict JSON: a
correlation that cannot be computed is null, never NaN).

The pre-registration of the test (docs/discussions/caa/prereg.md; plan v3 section 7), written with the user after
the tune results are read and before the test runs, is read here (``load_prereg``) because two stages need it: the
steer stage refuses the test part unless the file names the one setting it runs, and the evaluate stage records
the file's sha256 and makes that setting the headline.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from ...authorship.metrics.panel import PANEL_METRICS
from ...common.config import ConfigError
from ...common.runs import ROOT, UpstreamError, file_entry, resolve_run
from ..label.results import KNOWN, UNKNOWN

STAGE = "evaluate"

# The tables' names. GROUP_TABLE_* and PAPER_TABLE_* are named apart from authorship/papers.PAPERS_FILE and
# PAPER_COLUMNS (the dataset's papers_9108.csv), label/results.GROUP_COLUMNS (the label columns a split may take
# its groups from) and filter/results.GROUPS_FILE (its per-paper groups): the same name meant another thing.
TESTS_FILE = "tests.csv"
GROUP_TABLE_FILE = "groups.csv"
BINS_FILE = "bins.csv"
PAPER_TABLE_FILE = "papers.csv"
DIFFERENCE_FILE = f"{KNOWN}_minus_{UNKNOWN}.csv"   # the plan's "target gain minus control gain"
PROXY_FILE = "proxy.csv"
PROXY_RULE_FILE = "proxy_rule.json"

VARIANTS = ("all", "no_leak")           # every paper, or without the test papers that share an author key with a build paper
ALL, NO_LEAK = VARIANTS
BASELINE_COMPARISON = "baseline"        # the value of ``comparison`` for the test against the baseline
GROUP_ALL = "all"                       # the group label of every paper together (the pooled "push every paper, no oracle" result)
BIN_ALL = "all"                         # known_minus_unknown.csv -> bin: the rows over every citation bin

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
                   PROXY_RULE_FILE: PROXY_RULE_KEYS}


def _read(run: str | Path, name: str) -> pd.DataFrame:
    return pd.read_csv(resolve_run(run) / name, dtype={"paper_id": str} if name == PAPER_TABLE_FILE else None)


def load_proxy(run: str | Path) -> pd.DataFrame:
    return _read(run, PROXY_FILE)


def load_proxy_rule(run: str | Path) -> dict:
    """proxy_rule.json: the rule applied, the correlations and its outcome (PROXY_RULE_KEYS)."""
    return json.loads((resolve_run(run) / PROXY_RULE_FILE).read_text(encoding="utf-8"))


def load_tests(run: str | Path) -> pd.DataFrame:
    return _read(run, TESTS_FILE)


def load_groups(run: str | Path) -> pd.DataFrame:
    return _read(run, GROUP_TABLE_FILE)


def load_bins(run: str | Path) -> pd.DataFrame:
    return _read(run, BINS_FILE)


def load_papers(run: str | Path) -> pd.DataFrame:
    return _read(run, PAPER_TABLE_FILE)


def load_differences(run: str | Path) -> pd.DataFrame:
    """known_minus_unknown.csv (DIFFERENCE_COLUMNS)."""
    return _read(run, DIFFERENCE_FILE)


# ── the pre-registration file ────────────────────────────────────────────────

PREREG_TODO = "TODO"                                              # the placeholder mark of the template
# A placeholder is a TODO given as a value ("- Metric: TODO", "Setting id: `TODO`"); the template's own sentence
# "Every `TODO` below is a placeholder" is not one, so a fully written file is never refused for it.
PLACEHOLDER = re.compile(r":\s*`?TODO\b")
SETTING_LINE = re.compile(r"setting id:\s*`?([A-Za-z][\w.+-]*)`?", re.IGNORECASE)   # "Setting id: `real-c1-mean-L28-a0.08-p1gen-plus`"


def prereg_path(prereg: str | Path) -> Path:
    """The file, relative to the project root unless absolute or existing; it must exist (UpstreamError)."""
    p = Path(prereg)
    p = p if p.is_absolute() or p.exists() else ROOT / p
    if not p.exists():
        raise UpstreamError(f"the pre-registration file {prereg} does not exist")
    return p


def setting_id_of(text: str) -> str | None:
    """The setting id the file names (the first ``Setting id:`` line), or None."""
    m = SETTING_LINE.search(text)
    return m.group(1) if m else None


def load_prereg(prereg: str | Path, require_setting: bool = False) -> dict:
    """``{"file", "sha256", "setting_id"}`` of the pre-registration file. A file that still holds a placeholder is
    refused (ConfigError): fill it with the user before the test runs or is evaluated. With ``require_setting``
    (the test), a file without a ``Setting id:`` line is refused too."""
    p = prereg_path(prereg)
    text = p.read_text(encoding="utf-8")
    n = len(PLACEHOLDER.findall(text))
    if n:
        raise ConfigError(f"{p} still holds {n} {PREREG_TODO} placeholder{'s' if n > 1 else ''}: the pre-registration is not "
                          "written, so the test is neither run nor evaluated (fill docs/discussions/caa/prereg.md with the user first)")
    setting = setting_id_of(text)
    if require_setting and setting is None:
        raise ConfigError(f"{p} names no setting (a line 'Setting id: `<id>`'): the test runs exactly one pre-registered setting")
    return {**file_entry(p), "setting_id": setting}
