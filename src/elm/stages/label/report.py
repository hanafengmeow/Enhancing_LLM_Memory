"""Writing a label run's summary: bin_table.csv, rules.yaml, run.json (with the checks; it also
rebuilds data/INDEX.md) and README.md."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import yaml

from ...common import runs
from ...common.config import load_config
from .results import BINS_FILE, GROUPS, LABELS_FILE, OUTCOMES, PASSING, RECALL_LEVELS, RULES_FILE, STAGE

COLUMN_MEANINGS = {
    "paper_id, citation_bin, field": "The paper (from data/prepared/papers_9108.csv).",
    "recall_level": "From the unsteered open answer: R0 = no true author named (m = 0); R1 = some named but HR2 above the threshold; R2 = HR2 at or below it (mostly right).",
    "m, h, u, hr2, fa1": "The open answer's scores copied from the filter run (matched, hallucinated, unretrieved, HR2, first name = first true author).",
    "first_is_any_true": "1 if the first name written matches any true author.",
    "mc_team_a": "Orders (0-4) of the team multiple choice in which the true list's letter has the highest probability and the letter mass is at least letter_mass_min.",
    "mc_team_p_true, mc_team_p_min": "Mean and lowest probability of the true letter over the orders.",
    "mc_team_margin": "Mean over orders of (true letter's probability - the best false option's).",
    "mc_team_consistent_wrong": "True if the same false team was chosen in at least 3 orders.",
    "mc_team_mass_min": "Lowest sum of the four letters' probabilities over the orders.",
    "mc_team_outcome": "strong (a = 4), pass (a >= 3), uncertain (a = 2) or fail (a <= 1); under the tightened rule a pass needs a = 4 and p_true >= 0.5 (rules.yaml says which rule was applied).",
    "margin_pos1, margin_all, margin_any_first, own_margin": "From the gap run (empty without one): log p of the true first author minus the mean over 19 real teams of their first author's; the same averaged over every position; the best single true author as first name; true first author minus the model's own first name.",
    "group": "guard = R2; target = R0/R1 and a pass; control = R0/R1 and fail; excluded = uncertain.",
}
BIN_MEANINGS = {
    "bin, n": "Citation bin (last row `all`) and its papers.",
    "n_R0, n_R1, n_R2": "Papers per recall level.",
    "n_strong, n_pass, n_uncertain, n_fail": "Papers per multiple-choice outcome.",
    "n_guard, n_target, n_control, n_excluded": "Papers per group.",
    "pass_rate": "Share of papers with a passing outcome (strong or pass); the floor bin's value is the floor check.",
    "guard_pass_rate": "Share of guard (R2) papers that pass (the known-positive check); empty without guard papers.",
    "low_mass_share": "Share of multiple-choice orders whose letter mass is below letter_mass_min.",
}


def bin_table(df: pd.DataFrame) -> pd.DataFrame:
    """Counts per citation bin (plus an 'all' row), in config bin order; index ``bin``."""
    bins = [b for b in load_config()["prepare"]["bins"] if b in set(df["citation_bin"])]
    bins += sorted(set(df["citation_bin"]) - set(bins))
    rows = []
    for b in bins + ["all"]:
        g = df if b == "all" else df[df["citation_bin"] == b]
        guard = g[g["recall_level"] == "R2"]
        n_orders = int(g["mc_n_orders"].sum()) if "mc_n_orders" in g else 0
        rows.append({"bin": b, "n": len(g),
                     **{f"n_{lv}": int((g["recall_level"] == lv).sum()) for lv in RECALL_LEVELS},
                     **{f"n_{oc}": int((g["mc_team_outcome"] == oc).sum()) for oc in OUTCOMES},
                     **{f"n_{gr}": int((g["group"] == gr).sum()) for gr in GROUPS},
                     "pass_rate": g["mc_team_outcome"].isin(PASSING).mean() if len(g) else math.nan,
                     "guard_pass_rate": guard["mc_team_outcome"].isin(PASSING).mean() if len(guard) else math.nan,
                     "low_mass_share": g["mc_n_low_mass"].sum() / n_orders if n_orders else math.nan})
    return pd.DataFrame(rows).set_index("bin")


def _pct(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}%"


def write_report(run_dir: str | Path, df: pd.DataFrame, checks: dict, rules: dict, model: str,
                 upstream_runs: list[str], settings: dict) -> dict:
    """bin_table.csv, rules.yaml, run.json (status complete, the checks) and README.md. Returns the card."""
    run_dir = Path(run_dir)
    table = bin_table(df)
    table.round(4).to_csv(run_dir / BINS_FILE)
    with open(run_dir / RULES_FILE, "w", encoding="utf-8") as f:
        yaml.safe_dump({**rules, "rule_applied": checks["floor"]["rule_applied"]}, f, sort_keys=False)
    a, floor, kp = table.loc["all"], checks["floor"], checks["known_positive"]
    counts = ", ".join(f"{gr} {int(a[f'n_{gr}'])}" for gr in GROUPS)
    one_line = (f"{len(df)} papers: {counts} ({int(a['n_strong'])} strong); floor bin {floor['bin']} pass rate "
                f"{_pct(floor['pass_rate'])} -> {floor['rule_applied']} rule; guard pass rate {_pct(kp['pass_rate'])}")
    sentences = [
        f"Of {len(df)} papers, {int(a['n_R2'])} are recalled (R2, guard), {int(a['n_target'])} are targets "
        f"(held but not recalled; {int(a['n_strong'])} strong), {int(a['n_control'])} are controls and {int(a['n_excluded'])} are excluded.",
        f"The floor bin {floor['bin']} ({floor['n']} papers) has a pass rate of {_pct(floor['pass_rate'])} against a maximum of "
        f"{_pct(floor['max_pass_rate'])}: the {floor['rule_applied']} rule was applied.",
        f"{_pct(kp['pass_rate'])} of the {kp['n_guard']} guard papers pass the multiple choice (minimum {_pct(kp['min_pass_rate'])}): "
        + ("check passed." if kp["passed"] else "CHECK FAILED: the question or the letter reading is suspect." if kp["passed"] is False
           else "no guard papers, not checked."),
    ]
    if kp["passed"] is False:
        print(f"WARNING: {sentences[2]}")
    card = runs.write_run_card(run_dir, date=runs.today(), step=STAGE, model=model, settings=settings,
                               upstream_runs=upstream_runs, n_papers=len(df), status="complete",
                               one_line_result=one_line, result_sentences=sentences, checks=checks)
    _write_readme(run_dir, card, table)
    return card


def _write_readme(run_dir: Path, card: dict, table: pd.DataFrame) -> None:
    def rows(meanings):
        return [f"| `{k.replace(', ', '`, `')}` | {v} |" for k, v in meanings.items()]
    lines = [f"# Run `{card['run_id']}` -- label (plan v3 step 2): recall level, multiple-choice outcome, group", "",
             "Written by the code (`elm.stages.label.report`). Settings and checks are in `run.json`, the thresholds in `rules.yaml`.", "",
             "## Result in 3 sentences", ""] + [f"{i}. {s}" for i, s in enumerate(card.get("result_sentences", []), 1)] + ["",
             "## Files", "", "| File | One line / row is |", "|------|-------------------|",
             f"| `{LABELS_FILE}` | one paper |", f"| `{BINS_FILE}` | one citation bin (last row `all`) |",
             f"| `{RULES_FILE}` | the thresholds used and `rule_applied` (plain or tightened) |", "",
             f"### Columns of `{LABELS_FILE}`", "", "| Column | Meaning |", "|--------|---------|", *rows(COLUMN_MEANINGS), "",
             f"### Columns of `{BINS_FILE}`", "", "| Column | Meaning |", "|--------|---------|", *rows(BIN_MEANINGS), "",
             "## Per-bin table", "", "```", table.round(3).to_string(), "```"]
    (run_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
