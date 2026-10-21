"""Writing an E6 run: the counts (e6.csv), the AUC tables of the CPU part (e6_auc.csv, e6_heads.csv,
e6_baselines.csv; the names table and the tensors were written by the GPU part, measure.save_states), run.json
(status complete; the runs read, every input file with its sha256, the counts under checks.E6) and README.md:
the question, the counts, the best layer of every reading at every position (its training-fold AUC and its
shuffled-label AUC next to it) against the baselines, the best heads next to the shuffled-label null of the best
head, the code changes accepted, and every file's columns as the stage README defines them (analysis/report.
files_text)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from ....common import runs
from ....common.provenance import code_changes_lines
from ..inputs import EntryResult
from ..report import QUESTIONS, files_text
from ..results import AUC, BASELINES, HEADS, NAMES, STAGE, entry_file
from .measure import HIDDEN_DTYPE, HIDDEN_FILE, READOUTS_FILE, READ_AT
from .probe import FEATURE_SETS

TOP_HEADS = 10          # heads shown in the README (every head is in e6_heads.csv)


def write_recall_states_run(run_dir: str | Path, tables: dict[str, pd.DataFrame], counts: dict, settings: dict, model: str,
                            upstream_runs: list[str], inputs: dict, experiment: str | Path | None = None) -> dict:
    """The csv tables (``tables``: file name -> table; the names table is not rewritten when it is already there),
    the run card and README.md. Returns the card."""
    run_dir = Path(run_dir)
    for name, table in tables.items():
        if name == entry_file("E6", NAMES) and (run_dir / name).exists():
            continue
        table.to_csv(run_dir / name, index=False, float_format="%.6g")
    one_line = (f"E6: {counts.get('n_papers', 0)} papers, {counts.get('n_true', 0)} true and {counts.get('n_made_up', 0)} made-up names; "
                + "; ".join(f"best {fs} {_best(tables[entry_file('E6', AUC)], fs)}" for fs in FEATURE_SETS[:2]))
    card = runs.write_run_card(run_dir, date=runs.today(), step=STAGE, model=model, settings=settings, upstream_runs=upstream_runs,
                               inputs=inputs, status=runs.COMPLETE, one_line_result=one_line, entries_done=["E6"], skipped={},
                               missing_inputs={}, partial=None, checks={"E6": counts}, **runs.experiment_entry(experiment))
    (run_dir / "README.md").write_text(recall_states_readme(card, tables, counts), encoding="utf-8")
    return card


def _num(v, what: str) -> str:
    """"; train 0.95" for a value, "" for NaN."""
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else f"; {what} {v:.2f}"


def _best(auc_table: pd.DataFrame, feature_set: str, read_at: str | None = None) -> str:
    """"0.81 (sd 0.02; train 0.95; shuffled 0.52) at layer 24 (before)" for the best layer of a feature set (and
    position): its fold-mean AUC, the sd over the folds, the training-fold AUC and the shuffled-label AUC of that
    cell (each left out when NaN); "none" without a value."""
    t = auc_table[auc_table["feature_set"] == feature_set]
    if read_at is not None:
        t = t[t["read_at"] == read_at]
    t = t.dropna(subset=["auc_mean"])
    if t.empty:
        return "none"
    r = t.loc[t["auc_mean"].idxmax()]
    extra = _num(r["auc_sd"], "sd") + _num(r.get("auc_train_mean"), "train") + _num(r.get("auc_shuffled"), "shuffled")
    return f"{r['auc_mean']:.2f}" + (f" ({extra[2:]})" if extra else "") + f" at layer {int(r['layer'])}" + (f" ({r['read_at']})" if read_at is None else "")


def heads_null_line(counts: dict, n_shuffles: int) -> str:
    """The shuffled-label null of the best head: the maxima of the shuffles (``heads_shuffled_max``)."""
    maxima = [float(v) for v in counts.get("heads_shuffled_max") or []]
    if not maxima:
        return f"No shuffled-label null of the best head (n_label_shuffles {n_shuffles})."
    return (f"Shuffled-label null of the best head ({len(maxima)} shuffles, the labels permuted within each paper, every head's "
            f"AUC computed again): the highest head AUC was {np.mean(maxima):.3f} on average and {np.max(maxima):.3f} at most "
            f"(each shuffle: {', '.join(f'{v:.3f}' for v in maxima)}). A real rank-1 head below the most is what chance gives.")


def recall_states_readme(card: dict, tables: dict[str, pd.DataFrame], counts: dict) -> str:
    s = card["settings"]
    auc, heads, base = tables[entry_file("E6", AUC)], tables[entry_file("E6", HEADS)], tables[entry_file("E6", BASELINES)]
    n_shuffles = int(s.get("n_label_shuffles") or 0)
    lines = [f"# Run `{card['run_id']}` -- analysis E6: recall states (not a pipeline step)", "",
             "Written by the code (`elm.stages.analysis.recall_states.report`). Every file and column is defined in "
             "`src/elm/stages/analysis/README.md`; the runs read and every input file's sha256 are in `run.json`.", "",
             QUESTIONS["E6"], "",
             f"- Filter run: `{s['filter_run']}`; split `{s['split_tag']}`, parts {', '.join(s['parts'])}, groups {', '.join(s['groups'])}"
             + (f", limit {s['limit']} papers" if s.get("limit") else ""),
             f"- Papers with a mixed answer read: {counts.get('n_papers', 0)} (of {counts.get('n_mixed', 0)} mixed among "
             f"{counts.get('n_papers_asked', 0)} asked); names: {counts.get('n_true', 0)} true, {counts.get('n_made_up', 0)} made-up; "
             f"left out: {counts.get('n_weak', 0)} weak (last name only), {counts.get('n_not_in_text', 0)} not found in the text, "
             f"{counts.get('n_no_token', 0)} with no token; {counts.get('n_fallback', 0)} answers tokenised apart; "
             f"{counts.get('n_retokenised', 0)} answers whose token count is not the filter run's (`retokenised`); "
             f"{counts.get('n_papers_no_title', 0)} papers without the title in the prompt"
             + ("; the GPU part's counts were computed again from the answers and the names table (`counts_recovered`)"
                if counts.get("counts_recovered") else ""),
             f"- Model: {counts.get('n_layers', '?')} layers, {counts.get('n_heads', '?')} heads, {counts.get('d_model', '?')} dims; "
             f"{s['n_folds']} folds grouped by paper (seed {s['seed']}); probe L2 {s['probe_l2']}, at most {s['probe_iters']} iterations; "
             f"{n_shuffles} label shuffles; "
             f"a common surname: among the {s['n_common_surnames']} most common (count >= {counts.get('common_surname_min_count', '?')})",
             f"- Result: {card['one_line_result']}", "",
             "## The best layer of each reading (fold-mean AUC, true vs made-up names)", "",
             f"The maximum is selected over every layer ({counts.get('n_layers', '?')}) with {s['n_folds']}-fold cross-validation, so it "
             "is biased upward; `train` is the same probe's AUC on its training folds (far above the held-out one: memorised), and "
             f"`shuffled` is the held-out AUC of the same cell with the labels permuted within each paper ({n_shuffles} shuffles, mean): "
             "the null of that one cell, not of the maximum over layers.", "",
             "| Reading | " + " | ".join(READ_AT) + " |", "|---|" + "---|" * len(READ_AT),
             *[f"| {fs} | " + " | ".join(_best(auc, fs, r) for r in READ_AT) + " |" for fs in FEATURE_SETS], "",
             "## Baselines to beat", "", "```", base.round(4).to_string(index=False) if len(base) else "(empty)", "```", "",
             f"## The {TOP_HEADS} best heads (every head: `{entry_file('E6', HEADS)}`)", "",
             "```", heads.head(TOP_HEADS).round(4).to_string(index=False) if len(heads) else "(empty)", "```", "",
             heads_null_line(counts, n_shuffles), "",
             f"The hidden states are in `{HIDDEN_FILE}` ({str(HIDDEN_DTYPE).replace('torch.', '')} [n_names, {len(READ_AT)}, n_layers, d]; too "
             "big for git: in the cluster's clone and the Hugging Face backup), the attention masses and the logit lens in "
             f"`{READOUTS_FILE}` (about 41 MB for a full run of Qwen3-32B: in git, under the 95 MB rule), both indexed like "
             f"`{entry_file('E6', NAMES)}` (paper_id, name_index). No conclusion is drawn here: the AUCs are read against the "
             "baselines by hand (docs/discussions/analysis/README.md).", "",
             *code_changes_lines(card)]
    lines += files_text({"E6": EntryResult(tables)})
    return "\n".join(lines)
