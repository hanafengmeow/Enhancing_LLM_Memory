"""What a label run leaves for the later stages (the split first): its file names, their columns and
the loaders; plus the small loaders of the filter and gap files it reads.

The filter and gap files follow the contracts of docs/discussions/caa/plan_v3_code.md section 3.
Their loaders live here only until those stages publish their own ``load_*`` functions; the file
names come from the owning stage where they already exist (filter).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from ...common.files import read_jsonl
from ...common.runs import resolve_run
from ..filter.results import MC_FILE, OPEN_FILE

STAGE = "label"

LABELS_FILE = "paper_labels.csv"
BINS_FILE = "bin_table.csv"
RULES_FILE = "rules.yaml"

# The values of the label columns.
RECALL_LEVELS = ("R0", "R1", "R2")                       # names no true author / some / mostly right
OUTCOMES = ("strong", "pass", "uncertain", "fail")       # multiple-choice outcome (strong is a pass too)
PASSING = ("strong", "pass")
GROUPS = ("guard", "target", "control", "excluded")
GUARD, TARGET, CONTROL, EXCLUDED = GROUPS

LABEL_COLUMNS = ("paper_id", "citation_bin", "field", "recall_level", "m", "h", "u", "hr2", "fa1",
                 "first_is_any_true", "mc_team_a", "mc_team_p_true", "mc_team_p_min", "mc_team_margin",
                 "mc_team_consistent_wrong", "mc_team_mass_min", "mc_team_outcome",
                 "margin_pos1", "margin_all", "margin_any_first", "own_margin", "group")
BIN_COLUMNS = ("bin", "n", "n_R0", "n_R1", "n_R2", "n_strong", "n_pass", "n_uncertain", "n_fail",
               "n_guard", "n_target", "n_control", "n_excluded", "pass_rate", "guard_pass_rate",
               "low_mass_share")
# Every column this stage writes, per file (checked against README.md by tests/test_architecture.py).
WRITTEN_COLUMNS = {LABELS_FILE: LABEL_COLUMNS, BINS_FILE: BIN_COLUMNS}

# ── the upstream files (plan_v3_code.md section 3) ──────────────────────────
MC_KIND_TEAM = "team"                        # the multiple-choice kind every label uses
CANDIDATE_LOGP_FILE = "candidate_logp.jsonl"  # the gap run's per-candidate log p (one row per candidate)
TRUE_CANDIDATE = 0                           # candidate_index of the true list
OWN_FIRST_CANDIDATE = -1                     # candidate_index of the model's own first name
AUTHOR_FIRST_KIND = "author_first"           # rows with kind == this: one true author alone as the first name
N_FALSE_CANDIDATES = 19                      # candidate_index 1..19 = real teams of other papers


def load_labels(run: str | Path) -> pd.DataFrame:
    """paper_labels.csv of a label run (a reference such as ``label/<run id>``, or its folder)."""
    return pd.read_csv(resolve_run(run) / LABELS_FILE, dtype={"paper_id": str})


def load_rules(run: str | Path) -> dict:
    """rules.yaml of a label run: the thresholds it used and which rule was applied."""
    with open(resolve_run(run) / RULES_FILE, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_bin_table(run: str | Path) -> pd.DataFrame:
    return pd.read_csv(resolve_run(run) / BINS_FILE)


def papers_in_groups(run: str | Path, groups=None) -> pd.DataFrame:
    """The labels of the papers of some groups (default: every group but ``excluded``)."""
    df = load_labels(run)
    keep = [g for g in GROUPS if g != EXCLUDED] if groups is None else list(groups)
    return df[df["group"].isin(keep)]


# ── the filter and gap files ────────────────────────────────────────────────

def load_open_rows(filter_run: str | Path) -> pd.DataFrame:
    """open_results.jsonl of a filter run, one row per paper (the last row wins if a paper repeats)."""
    df = pd.DataFrame(read_jsonl(resolve_run(filter_run) / OPEN_FILE))
    return df.drop_duplicates("paper_id", keep="last") if len(df) else df


def load_mc_rows(filter_run: str | Path, kind: str = MC_KIND_TEAM) -> pd.DataFrame:
    """mc_results.jsonl of a filter run, the rows of one kind (one row per paper and order)."""
    rows = read_jsonl(resolve_run(filter_run) / MC_FILE)
    return pd.DataFrame([r for r in rows if r.get("kind", MC_KIND_TEAM) == kind])


def load_candidate_logp(gap_run: str | Path) -> dict[str, list[dict]]:
    """``{paper_id: [candidate rows]}`` of a gap run's candidate_logp.jsonl (per_name_logp per candidate)."""
    out: dict[str, list[dict]] = {}
    for r in read_jsonl(resolve_run(gap_run) / CANDIDATE_LOGP_FILE):
        out.setdefault(r["paper_id"], []).append(r)
    return out
