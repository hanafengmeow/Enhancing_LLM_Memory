"""What a label run leaves for the later stages (the split first): its file names, their columns, the values
of the label columns and the loaders of its files; plus the two loaders of the filter files the label stage
reads, as tables (through the filter stage's own loaders). The gap run is read through the gap stage's loader
(``stages/gap/results.load_candidate_logp``).

The filter and gap files follow the contracts of docs/discussions/caa/plan_v3_code.md section 3.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from ...authorship.metrics.margins import MARGIN_KEYS
from ...common.config import ConfigError
from ...common.runs import resolve_run
from ..filter.results import load_measure_mc, load_measure_open
from ..prepare.results import KIND_TEAM

STAGE = "label"

LABELS_FILE = "paper_labels.csv"
BINS_FILE = "bin_table.csv"
RULES_FILE = "rules.yaml"

# The values of the label columns.
RECALL_LEVELS = ("R0", "R1", "R2")                       # names no true author / some, HR2 above the threshold / mostly right
R0, R1, R2 = RECALL_LEVELS
INCOMPLETE = "incomplete"                                # not exactly N_ORDERS distinct team orders: no outcome
OUTCOMES = ("strong", "pass", "uncertain", "fail", INCOMPLETE)   # multiple-choice outcome (strong is a pass too)
RULED = OUTCOMES[:4]                                     # the outcomes a rule decides (incomplete is the same under both)
STRONG, PASS, UNCERTAIN, FAIL = RULED
PASSING = (STRONG, PASS)
# The groups (plan v3 1.5): recalled = says the authors (R2); known = cannot say them (R0/R1) but passes the multiple
# choice; unknown = cannot say them and fails it (a <= 1); notsure = cannot say them, uncertain (a = 2) or incomplete.
GROUPS = ("recalled", "known", "unknown", "notsure")
RECALLED, KNOWN, UNKNOWN, NOTSURE = GROUPS
# The names before 2026-10-18 (user: guard / target / control / excluded were ambiguous; docs/decisions.md) -> today's.
# Finished runs, splits and the configs of finished runs keep the old names: every loader maps them through here.
OLD_GROUP_NAMES = {"guard": RECALLED, "target": KNOWN, "control": UNKNOWN, "excluded": NOTSURE}
TIGHT = "_tight"                                         # suffix of the columns labelled with the tightened rule
GROUP_COLUMN = "group"                                   # the group under the plain rule
GROUP_COLUMNS = (GROUP_COLUMN, f"{GROUP_COLUMN}{TIGHT}")   # the columns a split may take its groups from (--group-column)
PASS_AGREE = ("both", "one", "neither")                  # pass under both draws of the false lists / under one / under neither

# The team kind's orders behind the outcome: tied top letters (the highest probability shared by two letters: no
# choice), the orders read, those below letter_mass_min, and whether exactly N_ORDERS distinct orders are there.
MC_COUNT_COLUMNS = ("mc_team_n_ties", "mc_n_orders", "mc_n_low_mass", "mc_orders_complete")
# The gap run's margins (authorship/metrics/margins) and the number of false lists they average over.
MARGIN_COLUMNS = (*MARGIN_KEYS, "n_false_lists")
# The second draw of the false lists (kind team_b, the sampled papers): the plain outcome under it, the
# agreement of the pass label, strong under both, and the group that needs the same verdict under both draws.
SECOND_DRAW_COLUMNS = ("mc_team_b_a", "mc_team_b_p_true", "mc_team_b_outcome", "pass_agree", "strong_both", "group_both")
SECOND_DRAW_BIN_COLUMNS = ("n_second_draw", "pass_agree_rate", "pass_kappa", "strong_both_share")
# The coauthor kind (data/prepared/mc_coauthor.jsonl; coauthor.py): its plain outcome and the knows_full_list mark.
COAUTHOR_COLUMNS = ("mc_coauthor_a", "mc_coauthor_p_true", "mc_coauthor_outcome", "knows_full_list",
                    f"mc_coauthor_outcome{TIGHT}", f"knows_full_list{TIGHT}")
COAUTHOR_BIN_COLUMNS = ("n_coauthor_items", "coauthor_pass_rate", "n_knows_full_list", "knows_full_list_share",
                        f"coauthor_pass_rate{TIGHT}", f"n_knows_full_list{TIGHT}")

LABEL_COLUMNS = ("paper_id", "citation_bin", "field", "recall_level", "m", "h", "u", "hr2", "fa1",
                 "first_is_any_true", "mc_team_a", "mc_team_p_true", "mc_team_p_min", "mc_team_margin",
                 "mc_team_consistent_wrong", "mc_team_mass_min", *MC_COUNT_COLUMNS, "mc_team_outcome",
                 *MARGIN_COLUMNS, GROUP_COLUMN,
                 f"mc_team_outcome{TIGHT}", f"{GROUP_COLUMN}{TIGHT}", *SECOND_DRAW_COLUMNS, *COAUTHOR_COLUMNS)
BIN_COLUMNS = ("bin", "n", *(f"n_{lv}" for lv in RECALL_LEVELS), *(f"n_{oc}" for oc in OUTCOMES),
               *(f"n_{gr}" for gr in GROUPS), "pass_rate", f"{RECALLED}_pass_rate",
               "low_mass_share", *(f"n_{oc}{TIGHT}" for oc in RULED), *(f"n_{gr}{TIGHT}" for gr in GROUPS),
               f"pass_rate{TIGHT}", f"{RECALLED}_pass_rate{TIGHT}", *SECOND_DRAW_BIN_COLUMNS, *COAUTHOR_BIN_COLUMNS)
# Every column this stage writes, per file (checked against README.md by tests/test_architecture.py).
WRITTEN_COLUMNS = {LABELS_FILE: LABEL_COLUMNS, BINS_FILE: BIN_COLUMNS}


# ── the old group names ──────────────────────────────────────────────────────

def new_group_name(name):
    """Today's name of a group: an old name (``target``) -> its new one (``known``); any other value (a new name,
    NaN, a part such as ``build``) unchanged."""
    return OLD_GROUP_NAMES.get(name, name) if isinstance(name, str) else name


def new_group_keys(groups):
    """A group setting with today's names: a list of group names, or ``{group: count}`` (an experiment's
    ``papers.groups``, a split card's fractions); a single name as ``new_group_name``. Example: ``{"target": 40,
    "control": 20}`` -> ``{"known": 40, "unknown": 20}``. Two keys that name one group (``target`` and ``known``)
    are refused (ConfigError)."""
    if isinstance(groups, dict):
        out = {new_group_name(k): v for k, v in groups.items()}
        if len(out) != len(groups):
            raise ConfigError(f"{sorted(groups)} names one group twice (its old and its new name)")
        return out
    if isinstance(groups, (list, tuple)):
        return type(groups)(new_group_name(g) for g in groups)
    return new_group_name(groups)


def old_column_names(columns) -> dict[str, str]:
    """{old name: today's} for the names among ``columns`` (today's names: a file's WRITTEN_COLUMNS, the keys of a
    settings section) that hold a group word between underscores, each old word singular or plural:
    ``n_known`` <- ``n_target`` and ``n_targets``, ``recalled_pass_rate_tight`` <- ``guard_pass_rate_tight``,
    ``n_states_unknown`` <- ``n_states_controls``. A name without a group word maps to nothing."""
    back = {new: old for old, new in OLD_GROUP_NAMES.items()}
    out = {}
    for c in columns:
        words = c.split("_")
        if any(w in back for w in words):
            for plural in ("", "s"):
                out["_".join(back[w] + plural if w in back else w for w in words)] = c
    return out


def with_new_group_names(df: pd.DataFrame, columns=(), value_columns=(*GROUP_COLUMNS, "group_both")) -> pd.DataFrame:
    """A table of a finished run or split read with today's group names: the names of the columns among ``columns``
    (today's names; ``old_column_names``) and the values of ``value_columns`` (those present) mapped by
    OLD_GROUP_NAMES. A table written with today's names comes back unchanged; one whose old and new names would
    give one column twice is refused (ValueError)."""
    df = df.rename(columns=old_column_names(columns))
    if df.columns.duplicated().any():
        raise ValueError(f"columns {sorted(set(df.columns[df.columns.duplicated()]))} come twice once the old group "
                         "names are read as today's")
    for c in value_columns:
        if c in df.columns:
            df[c] = df[c].map(new_group_name)
    return df


def with_new_group_settings(settings: dict, keys=()) -> dict:
    """A run's stored settings (run.json ``settings``) with today's group names, for runs.check_settings(recorded_as=)
    when a run started before 2026-10-18 is continued or asked again: an old key among ``old_column_names(keys)``
    renamed (a vectors run's ``n_states_controls``), and ``papers.groups`` (a steer run's ``{"target": 40}``) mapped.
    So the same run is recognised as the same run; run.json itself is never changed."""
    out = with_new_group_keys(settings, keys)
    papers = out.get("papers")
    if isinstance(papers, dict) and papers.get("groups"):
        out["papers"] = {**papers, "groups": new_group_keys(papers["groups"])}
    return out


def with_new_group_keys(settings: dict | None, keys) -> dict:
    """A settings section (an experiment's ``grid``, ``papers``) with today's key names: an old key among
    ``old_column_names(keys)`` (``n_states_controls``) -> today's (``n_states_unknown``); a section that names one
    setting under both is refused (ConfigError). None -> {}."""
    settings = dict(settings or {})
    renamed = old_column_names(keys)
    out = {renamed.get(k, k): v for k, v in settings.items()}
    if len(out) != len(settings):
        raise ConfigError(f"{sorted(settings)} names one setting twice (its old and its new name)")
    return out


def load_labels(run: str | Path) -> pd.DataFrame:
    """paper_labels.csv of a label run (a reference such as ``label/<run id>``, or its folder), with today's group
    names (a run before 2026-10-18 stores the old ones: OLD_GROUP_NAMES)."""
    return with_new_group_names(pd.read_csv(resolve_run(run) / LABELS_FILE, dtype={"paper_id": str}), LABEL_COLUMNS)


# A threshold renamed with its check (user, 2026-10-18: the check reads the recalled papers, and "known" is a group now).
OLD_RULE_NAMES = {"known_positive_min_pass_rate": "recalled_min_pass_rate"}


def load_rules(run: str | Path) -> dict:
    """rules.yaml of a label run: the thresholds it used, under today's names (OLD_RULE_NAMES; a run before 2026-10-18
    stored ``known_positive_min_pass_rate``; its file is never edited)."""
    with open(resolve_run(run) / RULES_FILE, encoding="utf-8") as f:
        rules = yaml.safe_load(f) or {}
    return {OLD_RULE_NAMES.get(k, k): v for k, v in rules.items()}


def load_bin_table(run: str | Path) -> pd.DataFrame:
    """bin_table.csv of a label run, with today's column names (``n_target`` of a run before 2026-10-18 -> ``n_known``)."""
    return with_new_group_names(pd.read_csv(resolve_run(run) / BINS_FILE), BIN_COLUMNS)


# ── the filter files ─────────────────────────────────────────────────────────

def load_open_rows(filter_run: str | Path) -> pd.DataFrame:
    """open_results.jsonl of a filter run as a table, one row per paper (the filter stage's loader: the last
    row wins if a paper repeats)."""
    return pd.DataFrame(load_measure_open(filter_run))


def load_mc_rows(filter_run: str | Path, kind: str = KIND_TEAM) -> pd.DataFrame:
    """mc_results.jsonl of a filter run, the rows of one kind as a table (one row per paper and order), through
    the filter stage's loader, which refuses old-format multiple choice, rows without a ``kind`` and an order
    written twice."""
    return pd.DataFrame(load_measure_mc(filter_run, kind))


# ── the label rules for a reader that writes no label run ────────────────────
# Another stage that describes a filter run with the labels' own rules (the analysis stage: recognition per bin, the
# second draw, the known group) calls these, never a copy of rules.py. The imports are inside the functions because
# rules.py and pipeline.py import this module.

def recall_levels(m, hr2) -> list[str]:
    """The recall level (R0 / R1 / R2, rules.recall_level with base.yaml label.recall_failure_threshold) of each
    answer, from two sequences of the same length: its ``m`` and its ``hr2``. ValueError for an answer that names
    true authors without a finite HR2 (a broken row)."""
    from .rules import load_rules, recall_level
    threshold = load_rules()["recall_failure_threshold"]
    return [recall_level(a, b, threshold) for a, b in zip(m, hr2)]


def label_papers(open_rows: pd.DataFrame, mc_rows: pd.DataFrame, papers: pd.DataFrame,
                 mc_rows_b: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """The labels of a filter run's rows without writing a label run: pipeline.build_labels with the rules of base.yaml
    -> label and no gap run (the margins stay NaN). ``open_rows`` and ``mc_rows`` (team kind) as load_open_rows and
    load_mc_rows give them, ``papers`` with paper_id, citation_bin and field, ``mc_rows_b`` the team_b orders (or
    None). Returns the paper table (LABEL_COLUMNS: recall_level, mc_team_a, mc_team_p_true, mc_team_outcome, group,
    the tightened labels, the second-draw columns) and the checks block, as a label run would write them."""
    from .pipeline import build_labels
    from .rules import load_rules
    return build_labels(open_rows, mc_rows, papers, None, load_rules(), mc_rows_b=mc_rows_b)


def pass_agreement(labels: pd.DataFrame) -> dict:
    """The agreement of the pass label between the two draws of the false lists over the papers of ``labels`` (a
    table from ``label_papers``): second_draw.second_draw_stats (n_second_draw, n_compared, n_both, n_one, n_neither,
    pass_agree_rate, pass_kappa, strong_both_share)."""
    from .second_draw import second_draw_stats
    return second_draw_stats(labels)
