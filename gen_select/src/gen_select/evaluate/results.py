"""What an evaluate run writes and how a reader gets it back: the files, every column with its meaning (the one
definition: the run's README and the step's README.md list these), the loaders and the run's README.

    data/runs/evaluate/<date>_<model>_<tag>/paper_values.csv.gz   one row per (setting, way, k, paper)
                                            summary.csv             one row per (setting, way, k, group, metric)
                                            contrasts.csv           the same, each sampled setting minus greedy
                                            found.csv               one row per (setting, k, group)
                                            figures/                drawn from summary.csv, contrasts.csv and found.csv (figures.py)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from shared_core.common.provenance import code_changes_lines
from shared_core.common.runs import UpstreamError

from ..common.answer_run import complete_run_dir
from .estimators import ANSWER, BEST, BEST_RULE, ORDER_RULE, POOL_RULE, POOLED
from .scoring import METRICS

STEP = "evaluate"
PAPER_VALUES_FILE = "paper_values.csv.gz"
SUMMARY_FILE = "summary.csv"
CONTRASTS_FILE = "contrasts.csv"
FOUND_FILE = "found.csv"
GREEDY = "greedy"                     # the setting name of the greedy baseline (one answer per paper)
ALL_PAPERS = "all"                    # the group of every paper

METRIC_COLUMNS = {
    "n_names": "names written (a: the panel's count per answer; pooled: distinct people)",
    "m": "M, true authors named (matched by the prior work's matcher at level 1-4)",
    "h": "H, made-up names (pooled: people none of whose spellings matched a true author)",
    "u": "U, true authors not named",
    "hr2": "HR2 = (H + U) / (M + H + U), the prior work's main rate, 1 minus the Jaccard similarity (0 = perfect)",
    "hr4": "HR4 = H / (M + H), the share of the names written that are made up (no value for a list with no name)",
    "hr5": "HR5 = U / (M + U), the share of the true authors not named",
    "perfect": "1 when H = 0 and U = 0 (every true author named, nothing made up), else 0",
    "named_any": "1 when M > 0 (at least one true author named), else 0",
}
assert tuple(METRIC_COLUMNS) == METRICS
WAY_TEXT = {ANSWER: "(a) the mean over the paper's answers of each answer's value",
            POOLED: "(b) the k answers' names as one deduplicated list",
            BEST: "(c) the maximum-M oracle: the one answer of the k with the most true authors (needs the answer key)"}
PAPER_COLUMNS = {
    "setting": f"'{GREEDY}' (the Step 1 greedy answer) or the sample run's temperature, 'T=<t>'",
    "temperature": "the sampling temperature (0 for greedy)",
    "sample_run": "the sample run the answers come from (empty for greedy)",
    "way": f"{ANSWER}, {POOLED} or {BEST} (WAYS; greedy: {ANSWER} only)",
    "k": f"answers per paper the value is over ({POOLED}, {BEST}); empty for {ANSWER}",
    "paper_id": "the paper (papers_9108.csv)",
    "citation_bin": "the paper's citation bin (the prior work's 13 bins)",
    **METRIC_COLUMNS,
}
SUMMARY_COLUMNS = {
    "setting": PAPER_COLUMNS["setting"], "temperature": PAPER_COLUMNS["temperature"], "way": PAPER_COLUMNS["way"],
    "k": PAPER_COLUMNS["k"],
    "group": f"'{ALL_PAPERS}', a group of bins (settings.groups: cold, mid, hot) or one citation bin",
    "metric": "a column of METRIC_COLUMNS",
    "n_papers": "papers with a value (HR4: papers whose list names somebody)",
    "mean": "the mean over those papers of the paper-level value (every paper weighs the same, as in the prior work)",
    "ci_low": "the lower end of the percentile bootstrap interval of the mean (papers resampled; settings.ci_level)",
    "ci_high": "the upper end of that interval",
}
CONTRAST_COLUMNS = {
    **{k: SUMMARY_COLUMNS[k] for k in ("setting", "temperature", "way", "k", "group", "metric")},
    "n_papers": "papers with a value in both the setting and greedy",
    "mean": "the mean over those papers of (the paper's value in the setting - its greedy value): positive = higher "
            "than greedy",
    "ci_low": "the lower end of the paired percentile bootstrap interval of that mean (the same resampled papers for "
              "both; pointwise, not joint over rows)",
    "ci_high": "the upper end of that interval",
}
FOUND_COLUMNS = {
    "setting": PAPER_COLUMNS["setting"], "temperature": PAPER_COLUMNS["temperature"], "k": PAPER_COLUMNS["k"],
    "group": SUMMARY_COLUMNS["group"],
    "n_papers": "papers of the group whose greedy answer named no true author (greedy M = 0)",
    "share": "the mean over those papers of the chance that at least one of k sampled answers names a true author "
             "(pooled named_any)",
    "ci_low": SUMMARY_COLUMNS["ci_low"], "ci_high": SUMMARY_COLUMNS["ci_high"],
}


def load_paper_values(ref: str | Path) -> pd.DataFrame:
    """paper_values.csv.gz of a complete evaluate run (common/answer_run.complete_run_dir refuses anything else)."""
    return _read(complete_run_dir(ref, STEP, PAPER_VALUES_FILE) / PAPER_VALUES_FILE, PAPER_COLUMNS)


def load_summary(run_dir: str | Path) -> pd.DataFrame:
    """summary.csv of a run folder (complete, or being finished by its own pipeline before the figures)."""
    return _read(Path(run_dir) / SUMMARY_FILE, SUMMARY_COLUMNS)


def load_contrasts(run_dir: str | Path) -> pd.DataFrame:
    return _read(Path(run_dir) / CONTRASTS_FILE, CONTRAST_COLUMNS)


def load_found(run_dir: str | Path) -> pd.DataFrame:
    return _read(Path(run_dir) / FOUND_FILE, FOUND_COLUMNS)


def _read(file: Path, columns: dict) -> pd.DataFrame:
    df = pd.read_csv(file, dtype={"paper_id": str, "group": str, "citation_bin": str})
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise UpstreamError(f"{file}: columns missing {missing}")
    return df


def _table(name: str, columns: dict) -> list[str]:
    return [f"## `{name}`", "", "| Column | Meaning |", "|---|---|", *(f"| {k} | {v} |" for k, v in columns.items()), ""]


def run_readme(card: dict) -> str:
    s = card.get("settings") or {}
    return "\n".join([
        f"# {card.get('run_id')}", "",
        "gen-select Step 4, the sampling statistics (gen_select/docs/designdoc.md): every answer scored with the prior "
        "work's metrics, then per paper (a) the mean per answer, (b) the pooled list of k answers, (c) the best of k "
        "answers; means over papers per citation bin and group with bootstrap intervals. CPU only.", "",
        f"- status: {card.get('status')}; settings: greedy + {[r['sample_run'] for r in s.get('sample_runs') or []]}",
        f"- k: {s.get('ks')}; orders per paper: {s.get('n_orders')} (seed {s.get('seed')}); bootstrap: {s.get('n_boot')} "
        f"resamples of the papers, level {s.get('ci_level')}; groups: {s.get('groups')}",
        f"- {ORDER_RULE}", f"- {POOL_RULE}", f"- {BEST_RULE}",
        *(f"- way {k}: {v}" for k, v in WAY_TEXT.items()),
        f"- experiment file: {(card.get('experiment') or {}).get('file')}; code commit: {card.get('git_commit')}", "",
        *_table(PAPER_VALUES_FILE, PAPER_COLUMNS), *_table(SUMMARY_FILE, SUMMARY_COLUMNS),
        *_table(CONTRASTS_FILE, CONTRAST_COLUMNS),
        *_table(FOUND_FILE, FOUND_COLUMNS),
        *code_changes_lines(card),
    ])
