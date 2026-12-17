"""What a score run writes and how it is read back: the files, every column with its meaning (the one definition; the
run's README prints them), the writer, the loader and the run's README.

    data/runs/score/<date>_<model>_<tag>/papers.csv   one row per paper (PAPER_COLUMNS)
                                         bins.csv     one row per citation bin, and one over all papers (BIN_COLUMNS)
                                         transitions.csv   one row per paper (TRANSITION_COLUMNS): only a run of a
                                                           source that declares TRANSITIONS (recognition_select)
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import pandas as pd
from shared_core.common.files import temp_file_for
from shared_core.common.provenance import code_changes_lines
from shared_core.common.runs import COMPLETE, UpstreamError, read_run_card, resolve_run, run_ref
from starts_choice.evaluate.results import BINS

from .answers import METRICS

STEP = "score"
PAPERS_FILE, BINS_FILE, TRANSITIONS_FILE = "papers.csv", "bins.csv", "transitions.csv"
ALL = "all"                                   # the citation_bin of the row over every paper
SIDES = ("baseline", "method")
SIDE_MEANING = {"baseline": "the same model's own greedy answer to the open question",
                "method": "the method's answers, one an order of the paper's question"}

PAPER_COLUMNS = {
    "paper_id": "the paper",
    "part": "its part of split v3 (build, tune, test)",
    "group": "its group in the split (known, notsure, recalled, unknown; Qwen3-32B's, from its Step 1 answers)",
    "citation_bin": "its citation bin (the dataset's)",
    "block_id": "its author block in the split (papers sharing an author; the unit the intervals resample)",
    "orders": "the orders of its question that were read (0: the paper was not asked; its one answer is then what the "
              "source gives for a paper without a question)",
    "baseline_answers": "answers scored on the baseline side (1: the greedy answer)",
    "method_answers": "answers scored on the method side (one an order; 1 for a paper not asked)",
    **{f"{side}_{x}": f"mean over the paper's {side} answers ({SIDE_MEANING[side]}): {meaning}"
       for side in SIDES for x, meaning in METRICS.items()},
    "gained": "(1 - baseline_any) x method_any: the chance that the paper goes from no true author named to at least one",
    "lost": "baseline_any x (1 - method_any): the chance that it goes from at least one true author named to none",
    "method_read": "the method's answers whose text a reader's label chose (final_answer; 0 for a source without readers)",
    "method_rule_agrees": "of those, the answers where the rule 'the last paragraph is the answer' picks what the reader picked",
    "method_cut_before_final": "of those, the answers a reader marked as cut before the final answer was given",
}
BIN_COLUMNS = {
    "citation_bin": f"the papers' citation bin (one of the dataset's {len(BINS)}), or '{ALL}'",   # 13: 0-2 .. 4097+
    "papers": "papers in the row",
    **{f"{side}_answers": f"answers scored on the {side} side, summed over the papers" for side in SIDES},
    **{f"{side}_answers_no_names": f"of those, the answers without names ({side})" for side in SIDES},
    **{f"{side}_papers_no_precision": f"papers without a {side} precision (none of its {side} answers has a name): left out "
                                      f"of {side}_precision" for side in SIDES},
    **{k: v for x, meaning in METRICS.items() for k, v in {
        f"baseline_{x}": f"mean over the papers of baseline_{x}: {meaning}",
        f"method_{x}": f"mean over the papers of method_{x}",
        f"d_{x}": f"mean paired difference per paper, method_{x} minus baseline_{x}",
        f"d_{x}_low": f"lower end of the interval of d_{x} (percentile bootstrap over author blocks; the level is the run's)",
        f"d_{x}_high": "upper end of that interval"}.items()},
    "d_precision_papers": "papers in d_precision (both sides have a precision)",
    "gained": "the papers' gained, summed: the expected number of papers gained when each is asked once",
    "lost": "the papers' lost, summed",
    "method_read": "the method's answers whose text a reader's label chose, summed",
    "method_rule_agrees": "of those, the answers where the last-paragraph rule agrees with the reader, summed",
    "method_cut_before_final": "of those, the answers marked cut before the final answer, summed",
}
TABLES = {PAPERS_FILE: PAPER_COLUMNS, BINS_FILE: BIN_COLUMNS}
# The extra table of a source that declares TRANSITIONS (design 7.4): never one of TABLES, so a run without it is
# complete as before and its README is unchanged. Indices are gold rows (from 0) as the scorer assigned them.
TRANSITION_COLUMNS = {
    "paper_id": "the paper",
    "part": "its part of split v3 (build, tune, test)",
    "citation_bin": "its citation bin (the dataset's)",
    "baseline_m": "M of the greedy answer (the baseline)",
    "method_m": "M of the method's one answer",
    "retained": "the gold rows both answers match (G & S), as a JSON list",
    "recovered": "the gold rows only the method's answer matches (S - G)",
    "lost": "the gold rows only the greedy answer matches (G - S)",
    "n_retained": "how many rows are retained; n_retained + n_lost = baseline_m",
    "n_recovered": "how many rows are recovered; n_retained + n_recovered = method_m",
    "n_lost": "how many rows are lost; n_recovered - n_lost = method_m - baseline_m",
    "gold_repeated": "the true list holds one string twice or more (each copy is its own row)",
    "gold_same_initial": "the true list holds two different strings with one surname and first initial "
                         "(shared_core.authorship.names.initial_surname)",
}
TRANSITION_GROUPS = ("all", "gold_repeated", "gold_same_initial", "unflagged")      # the counts a run card holds
WRITABLE = {**TABLES, TRANSITIONS_FILE: TRANSITION_COLUMNS}                          # what write_table writes


def write_table(run_dir: Path, name: str, rows: list[dict]) -> None:
    """Write a table of TABLES (or the transitions table) with its columns in their documented order, atomically; a row with a column the table
    does not document, or without one it does, is refused, and so is an empty table. No value (None, NaN) is written
    empty."""
    columns = list(WRITABLE[name])
    if not rows:
        raise ValueError(f"{name}: no rows")
    for i, r in enumerate(rows):
        if set(r) != set(columns):
            raise ValueError(f"{name} row {i}: the columns {sorted(set(r) ^ set(columns))} are too many or too few")
    blank = lambda v: "" if v is None or (isinstance(v, float) and math.isnan(v)) else v      # noqa: E731
    tmp = temp_file_for(run_dir / name)
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows({k: blank(v) for k, v in r.items()} for r in rows)
    tmp.replace(run_dir / name)


def complete_run_dir(ref: str | Path) -> Path:
    """The folder of a complete score run that holds its tables; UpstreamError otherwise."""
    d = resolve_run(ref)
    card = read_run_card(d)
    if not run_ref(d).startswith(f"{STEP}/") or not card or card.get("status") != COMPLETE:
        raise UpstreamError(f"{ref}: no complete {STEP} run there")
    missing = [f for f in TABLES if not (d / f).exists()]
    if missing:
        raise UpstreamError(f"{ref}: the complete run lacks {missing}")
    return d


def load_table(ref: str | Path, name: str) -> pd.DataFrame:
    """A table of a complete score run (``name``: a file of TABLES), ids and labels as text, no value as NaN."""
    if name not in TABLES:
        raise ValueError(f"{name}: not one of {list(TABLES)}")
    return pd.read_csv(complete_run_dir(ref) / name, dtype={"paper_id": str, "part": str, "group": str, "citation_bin": str})


def run_readme(card: dict) -> str:
    """A run's README.md: what it is, what it read, the rules it scored by, its counts, every table with its columns."""
    s, w = card.get("settings") or {}, card.get("written") or {}
    source, base, rules, boot = s.get("source") or {}, s.get("baseline") or {}, s.get("rules") or {}, s.get("bootstrap") or {}
    partial = s.get("partial")
    tables = []
    shown = WRITABLE if "transitions" in card else TABLES
    for name, columns in shown.items():
        tables += [f"## `{name}`", "", "| Column | Meaning |", "|---|---|", *(f"| `{k}` | {v} |" for k, v in columns.items()), ""]
    return "\n".join([
        f"# {card.get('run_id')}", "",
        "analysis score (analysis/src/analysis/score/README.md): the method's answers and the same model's own greedy "
        "answer, read and scored by the same steps; per paper the mean over the orders of its question; per citation bin "
        "the means, the paired difference (method minus baseline) and its interval over author blocks. Counts are means "
        "per paper. CPU only.", "",
        *([f"**A partial set: shards {partial} of {source.get('shards')} only.** The papers of the other shards are not in "
           "this run.", ""] if partial else []),
        f"- status: {card.get('status')}; model: {s.get('model')}; papers: {s.get('papers')} ({s.get('n_papers')})",
        f"- source: {source.get('kind')}: " + ", ".join(f"{k} {v}" for k, v in source.items() if k != "kind"),
        f"- runs read: {s.get('source_runs')}",
        f"- baseline: {base}; read from: {s.get('baseline_source')}",
        f"- intervals: {boot.get('n')} resamples of the author blocks, seed {boot.get('seed')}, level {boot.get('level')}",
        f"- written: {w}",
        f"- answers: {card.get('answers')}",
        f"- readers (final_answer): {card.get('readers')}", "",
        *([f"- retained, recovered and lost gold rows ({TRANSITIONS_FILE}), counts by group: {card['transitions']}", ""]
          if "transitions" in card else []),
        "## Rules", "", "| Rule | As scored |", "|---|---|", *(f"| {k} | {v} |" for k, v in rules.items()), "",
        f"- experiment file: {(card.get('experiment') or {}).get('file')}; code commit: {card.get('git_commit')}", "",
        *tables,
    ] + code_changes_lines(card))
