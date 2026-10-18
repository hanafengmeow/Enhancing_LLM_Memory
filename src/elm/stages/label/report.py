"""Writing a label run's summary: bin_table.csv (both labels), rules.yaml, run.json (with the checks and
``checks_passed``; it also rebuilds data/INDEX.md) and README.md."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import yaml

from ...authorship.papers import bins_in_order
from ...common import runs
from .coauthor import coauthor_stats
from .results import (
    BINS_FILE, COAUTHOR_BIN_COLUMNS, GROUPS, INCOMPLETE, KNOWN, LABELS_FILE, NOTSURE, OUTCOMES, R2, RECALL_LEVELS, RECALLED,
    RULED, RULES_FILE, SECOND_DRAW_BIN_COLUMNS, STAGE, TIGHT, UNKNOWN,
)
from .rules import pass_rate
from .second_draw import second_draw_stats

COLUMN_MEANINGS = {
    "paper_id, citation_bin, field": "The paper (from data/prepared/papers_9108.csv).",
    "recall_level": "From the unsteered open answer: R0 = no true author named (m = 0); R1 = some named but HR2 above the threshold; R2 = HR2 at or below it (mostly right).",
    "m, h, u, hr2, fa1": "The open answer's scores copied from the filter run (matched, hallucinated, unretrieved, HR2, first name = first true author).",
    "first_is_any_true": "1 if the first name written matches any true author.",
    "mc_team_a": "Orders (0-4) of the team multiple choice in which the true list's letter has the highest probability and the letter mass is at least letter_mass_min.",
    "mc_team_p_true, mc_team_p_min": "Mean and lowest probability of the true letter over the orders.",
    "mc_team_margin": "Mean over orders of (true letter's probability - the best false option's).",
    "mc_team_consistent_wrong": "True if the same false team was chosen in at least 3 orders.",
    "mc_team_mass_min": "Lowest sum of the four letters' probabilities over the orders (a missing or NaN mass is left out and never counts as enough).",
    "mc_team_n_ties": "Orders whose highest letter probability is shared by two letters: no choice (not won, and no false team chosen for consistent_wrong).",
    "mc_n_orders, mc_n_low_mass, mc_orders_complete": "The team orders read, those whose letter mass is below letter_mass_min (or unknown), and whether exactly 4 distinct orders are there.",
    "mc_team_outcome": "Plain rule: strong (a = 4), pass (a >= 3), uncertain (a = 2) or fail (a <= 1); incomplete when the paper does not have exactly 4 distinct team orders (no outcome).",
    "margin_pos1, margin_all, margin_any_first, own_margin": "From the gap run (empty without one): log p of the true first author minus the mean over 19 real teams of their first author's; the same averaged over every position; the best single true author as first name; true first author minus the model's own first name.",
    "n_false_lists": "The real teams the margins average over (19 unless the paper's pool was short; 0 without candidate rows; empty without a gap run).",
    "group": "Plain rule: recalled = R2 (says the authors); known = R0/R1 and a pass; unknown = R0/R1 and fail; notsure = R0/R1 and uncertain or incomplete.",
    f"mc_team_outcome{TIGHT}, group{TIGHT}": "The same two labels under the tightened rule (a pass needs a = 4 and p_true >= tightened.min_p_true; a = 2 or 3 is uncertain). Always written; preferred when the floor check is exceeded (run.json -> checks.floor).",
    "mc_team_b_a, mc_team_b_p_true": "The second draw of the false lists (kind team_b, the sampled papers; empty without one): orders won and mean probability of the true letter.",
    "mc_team_b_outcome": "Plain rule on the second draw; incomplete without its 4 orders; empty without a second draw.",
    "pass_agree": "both / one / neither: the paper passes under both draws, under one of them, under neither (empty unless both outcomes are complete).",
    "strong_both": "True if a = 4 under both draws (strong under both); empty like pass_agree.",
    "group_both": "The same verdict under both draws: known when both pass, unknown when both fail (a <= 1), recalled for a recalled paper (R2) whatever the draws say, notsure otherwise; empty without a comparison. The group of a paper stays the first draw's.",
    "mc_coauthor_a, mc_coauthor_p_true": "The coauthor multiple choice (the true list vs three lists that each replace the same author by a real co-author of the first author; empty without an item): orders won and mean probability of the true letter.",
    "mc_coauthor_outcome": "Plain rule on the coauthor orders (strong, pass, uncertain, fail; incomplete without exactly 4 distinct orders); empty without an item.",
    "knows_full_list": "True for a known paper that also passes the coauthor question, False for a known paper whose complete coauthor outcome does not pass; empty otherwise. It never changes the group.",
    f"mc_coauthor_outcome{TIGHT}, knows_full_list{TIGHT}": "The same under the tightened rule (a = 4 and mean true-letter probability >= 0.5), the mark for the known papers of group_tight.",
}
BIN_MEANINGS = {
    "bin, n": "Citation bin (last row `all`) and its papers.",
    "n_R0, n_R1, n_R2": "Papers per recall level.",
    "n_strong, n_pass, n_uncertain, n_fail, n_incomplete": "Papers per multiple-choice outcome (plain rule; incomplete = not exactly 4 distinct team orders).",
    "n_recalled, n_known, n_unknown, n_notsure": "Papers per group (plain rule).",
    "pass_rate": "Share of complete papers with a passing outcome (strong or pass); the floor bin's value is the floor check.",
    "recalled_pass_rate": "Share of complete recalled (R2) papers that pass (the known-positive check); empty without recalled papers.",
    "low_mass_share": "Share of multiple-choice orders whose letter mass is below letter_mass_min (the letter-mass check on the `all` row).",
    f"n_strong{TIGHT}, n_pass{TIGHT}, n_uncertain{TIGHT}, n_fail{TIGHT}": "Papers per outcome under the tightened rule (incomplete is the same under both rules).",
    f"n_recalled{TIGHT}, n_known{TIGHT}, n_unknown{TIGHT}, n_notsure{TIGHT}": "Papers per group under the tightened rule (recalled is the same under both rules).",
    f"pass_rate{TIGHT}, recalled_pass_rate{TIGHT}": "The two rates under the tightened rule.",
    "n_second_draw": "Papers with the second draw of the false lists (kind team_b).",
    "pass_agree_rate": "Share of the compared papers (both outcomes complete) whose pass label is the same under both draws (pass_agree both or neither); empty without compared papers.",
    "pass_kappa": "Cohen's kappa of the pass label between the two draws over the compared papers; empty when both labels are constant.",
    "strong_both_share": "Share of the compared papers that are strong (a = 4) under both draws.",
    "n_coauthor_items": "Papers of the bin with coauthor orders.",
    "coauthor_pass_rate": "Share of the complete coauthor outcomes that pass (strong or pass); empty without any.",
    "n_knows_full_list": "Known papers of the bin marked knows_full_list.",
    "knows_full_list_share": "That count over the known papers judged (with a complete coauthor outcome); empty without any.",
    f"coauthor_pass_rate{TIGHT}, n_knows_full_list{TIGHT}": "The coauthor pass rate and the marked known papers under the tightened rule.",
}


def bin_table(df: pd.DataFrame) -> pd.DataFrame:
    """Counts per citation bin (plus an 'all' row), in config bin order, under both rules; index ``bin``."""
    bins = bins_in_order(df["citation_bin"])
    rows = []
    for b in bins + ["all"]:
        g = df if b == "all" else df[df["citation_bin"] == b]
        recalled = g[g["recall_level"] == R2]
        n_orders = int(g["mc_n_orders"].sum()) if "mc_n_orders" in g else 0
        row = {"bin": b, "n": len(g), **{f"n_{lv}": int((g["recall_level"] == lv).sum()) for lv in RECALL_LEVELS},
               **{f"n_{oc}": int((g["mc_team_outcome"] == oc).sum()) for oc in OUTCOMES},
               **{f"n_{gr}": int((g["group"] == gr).sum()) for gr in GROUPS},
               "pass_rate": pass_rate(g["mc_team_outcome"]), f"{RECALLED}_pass_rate": pass_rate(recalled["mc_team_outcome"]),
               "low_mass_share": g["mc_n_low_mass"].sum() / n_orders if n_orders else math.nan}
        row.update({f"n_{oc}{TIGHT}": int((g[f"mc_team_outcome{TIGHT}"] == oc).sum()) for oc in RULED})
        row.update({f"n_{gr}{TIGHT}": int((g[f"group{TIGHT}"] == gr).sum()) for gr in GROUPS})
        row[f"pass_rate{TIGHT}"] = pass_rate(g[f"mc_team_outcome{TIGHT}"])
        row[f"{RECALLED}_pass_rate{TIGHT}"] = pass_rate(recalled[f"mc_team_outcome{TIGHT}"])
        second = second_draw_stats(g)
        row.update({k: math.nan if second[k] is None else second[k] for k in SECOND_DRAW_BIN_COLUMNS})
        co = coauthor_stats(g)
        row.update({k: math.nan if co[k] is None else co[k] for k in COAUTHOR_BIN_COLUMNS})
        rows.append(row)
    return pd.DataFrame(rows).set_index("bin")


def checks_passed(checks: dict) -> bool:
    """True only when the known-positive and the letter-mass checks both passed (a check that could
    not run, e.g. without recalled papers, does not count as passed): the split stage refuses a label run
    whose value is false unless told otherwise."""
    return checks["known_positive"]["passed"] is True and checks["letter_mass"]["passed"] is True


def floor_verdict(floor: dict) -> str:
    """What the floor check (``checks.floor``) means for the split, in words: the plain labels hold; or the
    split refuses ``--group-column group`` and takes the tightened labels; or it refuses both columns (the
    tightened rate is above the maximum too); or no floor paper was labelled."""
    if floor["exceeded"] is None:
        return "no complete floor paper, not checked (the split refuses it unless --allow-failed-floor-check)"
    if not floor["exceeded"]:
        return "the plain labels hold"
    if floor.get("exceeded_tight"):
        return "even the tightened labels exceed it (the split refuses both group columns unless --allow-failed-floor-check)"
    return "the tightened labels are the ones to use (the split refuses --group-column group unless --allow-failed-floor-check)"


def _pct(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}%"


def write_report(run_dir: str | Path, df: pd.DataFrame, checks: dict, rules: dict, model: str,
                 upstream_runs: list[str], settings: dict) -> dict:
    """bin_table.csv, rules.yaml, run.json (status complete, the checks, ``checks_passed``) and README.md.
    Returns the card."""
    run_dir = Path(run_dir)
    table = bin_table(df)
    table.round(4).to_csv(run_dir / BINS_FILE)
    with open(run_dir / RULES_FILE, "w", encoding="utf-8") as f:
        yaml.safe_dump(dict(rules), f, sort_keys=False)
    a, floor, kp, lm = table.loc["all"], checks["floor"], checks["known_positive"], checks["letter_mass"]
    sd = checks.get("second_draw") or {"n_second_draw": 0}
    ca = checks.get("coauthor") or {"n_coauthor_items": 0}
    passed = checks_passed(checks)
    counts = ", ".join(f"{gr} {int(a[f'n_{gr}'])}" for gr in GROUPS)
    prefer = floor_verdict(floor)
    kappa = "n/a" if sd.get("pass_kappa") is None else f"{sd['pass_kappa']:.2f}"
    # the incomplete papers among the notsure ones (an incomplete R2 paper is recalled, not notsure)
    n_notsure_incomplete = int(((df["group"] == NOTSURE) & (df["mc_team_outcome"] == INCOMPLETE)).sum())
    cov = checks.get("gap_coverage")
    coverage = (f" The gap run has candidate rows for {cov['n_with_candidates']} of the {cov['n_papers']} papers "
                f"({cov['n_without_candidates']} without: their margins are empty)." if cov else " No gap run: the margins are empty.")
    other = checks.get("letter_mass_other_kinds") or {}
    other_mass = "".join(f" {k} orders: {_pct(v['low_mass_share'])} of {v['n_orders']} below the letter mass"
                         f"{' (ABOVE the maximum; reported only)' if v['over_max'] else ''}." for k, v in other.items() if v["n_orders"])
    second = (f" Second draw of the false lists for {sd['n_second_draw']} papers ({sd['n_compared']} compared): the pass label "
              f"agrees for {_pct(sd['pass_agree_rate'])} (kappa {kappa}), {_pct(sd['strong_both_share'])} strong under both."
              if sd["n_second_draw"] else "")
    one_line = (f"{len(df)} papers: {counts} ({int(a['n_strong'])} strong, {int(a[f'n_{INCOMPLETE}'])} incomplete); "
                f"floor bin {floor['bin']} pass rate {_pct(floor['pass_rate'])} -> {prefer}; recalled pass rate "
                f"{_pct(kp['pass_rate'])}; low-mass orders {_pct(lm['low_mass_share'])}; checks {'passed' if passed else 'FAILED'}"
                + (f"; second draw: pass label agrees {_pct(sd['pass_agree_rate'])} of {sd['n_compared']}" if sd["n_second_draw"] else "")
                + (f"; coauthor kind: {ca['n_knows_full_list']} of {ca[f'n_{KNOWN}_judged']} judged known papers know the full list"
                   if ca["n_coauthor_items"] else ""))
    kp_text = ("check passed" if kp["passed"] else "CHECK FAILED: the question or the letter reading is suspect"
               if kp["passed"] is False else "no recalled papers, not checked")
    lm_text = ("check passed" if lm["passed"] else "CHECK FAILED: the model does not answer with a letter"
               if lm["passed"] is False else "no orders, not checked")
    sentences = [
        f"Of {len(df)} papers, {int(a['n_R2'])} are recalled (R2), {int(a[f'n_{KNOWN}'])} are known "
        f"(held but not recalled; {int(a['n_strong'])} strong), {int(a[f'n_{UNKNOWN}'])} are unknown and {int(a[f'n_{NOTSURE}'])} are "
        f"notsure ({n_notsure_incomplete} of them without a complete multiple choice); under the tightened rule "
        f"{int(a[f'n_{KNOWN}{TIGHT}'])} known, {int(a[f'n_{UNKNOWN}{TIGHT}'])} unknown, {int(a[f'n_{NOTSURE}{TIGHT}'])} notsure."
        + coverage,
        f"The floor bin {floor['bin']} ({floor['n']} papers) has a pass rate of {_pct(floor['pass_rate'])} against a maximum of "
        f"{_pct(floor['max_pass_rate'])} ({_pct(floor['pass_rate_tight'])} under the tightened rule; over its {floor['n_not_recalled']} "
        f"R0/R1 papers {_pct(floor['pass_rate_not_recalled'])}): {prefer}; both labels are written.",
        f"{_pct(kp['pass_rate'])} of the {kp[f'n_{RECALLED}']} recalled papers pass the multiple choice (minimum {_pct(kp['min_pass_rate'])}): "
        f"{kp_text}; {_pct(lm['low_mass_share'])} of the {lm['n_orders']} orders have a letter mass below "
        f"{rules['letter_mass_min']} (maximum {_pct(lm['max_share'])}): {lm_text}; checks_passed = {str(passed).lower()}."
        + other_mass + second,
    ]
    if not passed:
        print(f"WARNING: {sentences[2]}")
    card = runs.write_run_card(run_dir, date=runs.today(), step=STAGE, model=model, settings=settings,
                               upstream_runs=upstream_runs, n_papers=len(df), status=runs.COMPLETE,
                               one_line_result=one_line, result_sentences=sentences, checks=checks, checks_passed=passed)
    _write_readme(run_dir, card, table)
    return card


def _write_readme(run_dir: Path, card: dict, table: pd.DataFrame) -> None:
    def rows(meanings):
        return [f"| `{k.replace(', ', '`, `')}` | {v} |" for k, v in meanings.items()]
    lines = [f"# Run `{card['run_id']}` -- label (plan v3 step 2): recall level, multiple-choice outcome, group", "",
             "Written by the code (`elm.stages.label.report`). Settings, checks and `checks_passed` are in `run.json`, the thresholds in `rules.yaml`.", "",
             "## Result in 3 sentences", ""] + [f"{i}. {s}" for i, s in enumerate(card.get("result_sentences", []), 1)] + ["",
             "## Files", "", "| File | One line / row is |", "|------|-------------------|",
             f"| `{LABELS_FILE}` | one paper (both labels: plain, and `{TIGHT}` under the tightened rule) |",
             f"| `{BINS_FILE}` | one citation bin (last row `all`) |",
             f"| `{RULES_FILE}` | the thresholds used |", "",
             f"### Columns of `{LABELS_FILE}`", "", "| Column | Meaning |", "|--------|---------|", *rows(COLUMN_MEANINGS), "",
             f"### Columns of `{BINS_FILE}`", "", "| Column | Meaning |", "|--------|---------|", *rows(BIN_MEANINGS), "",
             "## Per-bin table", "", "```", table.round(3).to_string(), "```"]
    (run_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
