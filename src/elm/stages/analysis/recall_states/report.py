"""Writing an E6 run: the counts (e6.csv), the relabelled names table (e6_names.csv: the GPU part wrote it with the
panel's labels, the CPU part writes it again with ``kind`` relabelled and ``surname_count`` without the paper's own
authors, labels.py), the tables of the CPU part (e6_auc.csv, e6_heads.csv, e6_baselines.csv, e6_maxima.csv), run.json
(status complete; the runs read, every input file with its sha256, the counts under checks.E6) and README.md: the
question, the counts and the names left out, the lens check, the subsets of names and why, per subset the best layer
of every reading at every position (its training-fold and shuffled-label AUCs next to it), every maximum next to its
shuffled-label null, the baselines, the best heads, the code changes accepted, and every file's columns as the stage
README defines them (analysis/report.files_text)."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from ....common import runs
from ....common.files import write_text_atomic
from ....common.provenance import code_changes_lines
from ..inputs import EntryResult
from ..report import QUESTIONS, files_text
from ..results import ALL, AUC, BASELINES, HEADS, MAXIMA, NAMES, STAGE, entry_file
from .measure import HIDDEN_DTYPE, HIDDEN_FILE, READOUTS_FILE, READ_AT
from .probe import FEATURE_SETS, HIDDEN
from .tables import NOT_RETOKENISED, POS2PLUS, SUBSETS, SWEEP_SUBSETS

TOP_HEADS = 10          # heads shown in the README per subset (every head is in e6_heads.csv)
SUBSET_TEXT = {ALL: "every true and made-up name",
               POS2PLUS: "the names at list position 2 or later: the first name's \"before\" token is always the prompt's last token "
                         "(and its first token has no leading space), so a reading there can separate position 1 from the rest, and "
                         "true names are at position 1 more often; within-paper label shuffles keep that link broken in the null too",
               NOT_RETOKENISED: "the names of the rows whose re-tokenised answer has the filter run's token count (`retokenised` 0): "
                                "their first token is the one the model wrote"}


def write_recall_states_run(run_dir: str | Path, tables: dict[str, pd.DataFrame], counts: dict, settings: dict, model: str,
                            upstream_runs: list[str], inputs: dict, experiment: str | Path | None = None) -> dict:
    """The csv tables (``tables``: file name -> table; the names table through a temporary file and a rename: its
    presence says the states are stored), the run card and README.md. Returns the card."""
    run_dir = Path(run_dir)
    for name, table in tables.items():
        if name == entry_file("E6", NAMES):
            write_text_atomic(run_dir / name, table.to_csv(index=False))
        else:
            table.to_csv(run_dir / name, index=False, float_format="%.6g")
    auc = tables[entry_file("E6", AUC)]
    one_line = (f"E6: {counts.get('n_papers', 0)} papers, {counts.get('n_true', 0)} true and {counts.get('n_made_up', 0)} made-up names "
                f"({counts.get('n_repeat', 0)} repeat, {counts.get('n_split_half', 0)} split_half left out); "
                f"best hidden {_best(auc, HIDDEN)}; at list position >= 2 {_best(auc, HIDDEN, subset=POS2PLUS)}")
    card = runs.write_run_card(run_dir, date=runs.today(), step=STAGE, model=model, settings=settings, upstream_runs=upstream_runs,
                               inputs=inputs, status=runs.COMPLETE, one_line_result=one_line, entries_done=["E6"], skipped={},
                               missing_inputs={}, partial=None, checks={"E6": counts}, **runs.experiment_entry(experiment))
    (run_dir / "README.md").write_text(recall_states_readme(card, tables, counts), encoding="utf-8")
    return card


def _num(v, what: str) -> str:
    """"; train 0.95" for a value, "" for NaN."""
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else f"; {what} {v:.2f}"


def _best(auc_table: pd.DataFrame, feature_set: str, read_at: str | None = None, subset: str = ALL) -> str:
    """"0.81 (sd 0.02; train 0.95; shuffled 0.52) at layer 24 (before)" for the best layer of a feature set in a subset
    (and position): its fold-mean AUC, the sd over the folds, the training-fold AUC and the mean of that cell's
    shuffled-label AUCs (each left out when NaN); "none" without a value."""
    t = auc_table[(auc_table["feature_set"] == feature_set) & (auc_table["subset"] == subset)]
    if read_at is not None:
        t = t[t["read_at"] == read_at]
    t = t.dropna(subset=["auc_mean"])
    if t.empty:
        return "none"
    r = t.loc[t["auc_mean"].idxmax()]
    extra = _num(r["auc_sd"], "sd") + _num(r.get("auc_train_mean"), "train") + _num(r.get("auc_shuffled"), "shuffled")
    return f"{r['auc_mean']:.2f}" + (f" ({extra[2:]})" if extra else "") + f" at layer {int(r['layer'])}" + (f" ({r['read_at']})" if read_at is None else "")


def _f(v, digits: int = 3) -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{digits}f}"


def maxima_lines(maxima: pd.DataFrame) -> list[str]:
    """The table of every maximum next to its shuffled-label null (one row per subset, reading and position)."""
    if maxima.empty:
        return ["(no maximum)"]
    lines = ["| Subset | Reading | Position | Candidates | Best AUC (where) | Shuffled maxima: mean / max | Shuffles at or above | p |",
             "|---|---|---|---|---|---|---|---|"]
    for r in maxima.itertuples(index=False):
        where = "-" if math.isnan(float(r.best_layer)) else f"layer {int(r.best_layer)}" + (
            "" if math.isnan(float(r.best_head)) else f", head {int(r.best_head)}")
        null = f"{_f(r.shuffled_max_mean)} / {_f(r.shuffled_max_max)}" if r.n_shuffles else "no null"
        lines.append(f"| {r.subset} | {r.feature_set} | {r.read_at} | {r.n_candidates} | {_f(r.auc_max)} ({where}) | {null} | "
                     f"{r.n_shuffled_at_or_above if r.n_shuffles else '-'} of {r.n_shuffles} | {_f(r.p_max)} |")
    return lines


def _text(t: pd.DataFrame) -> str:
    return t.round(4).to_string(index=False) if len(t) else "(empty)"


def recall_states_readme(card: dict, tables: dict[str, pd.DataFrame], counts: dict) -> str:
    s = card["settings"]
    auc, heads, base = tables[entry_file("E6", AUC)], tables[entry_file("E6", HEADS)], tables[entry_file("E6", BASELINES)]
    maxima = tables[entry_file("E6", MAXIMA)]
    n_shuffles = int(s.get("n_label_shuffles") or 0)
    by_subset = counts.get("n_by_subset") or {}
    by_kind = counts.get("n_lens_not_top1_by_kind") or {}
    lines = [f"# Run `{card['run_id']}` -- analysis E6: recall states (not a pipeline step)", "",
             "Written by the code (`elm.stages.analysis.recall_states.report`). Every file and column is defined in "
             "`src/elm/stages/analysis/README.md`; the runs read and every input file's sha256 are in `run.json`.", "",
             QUESTIONS["E6"], "",
             f"- Filter run: `{s['filter_run']}`; split `{s['split_tag']}`, parts {', '.join(s['parts'])}, groups {', '.join(s['groups'])}"
             + (f", limit {s['limit']} papers" if s.get("limit") else ""),
             f"- Papers with a mixed answer read: {counts.get('n_papers', 0)} (of {counts.get('n_mixed', 0)} mixed among "
             f"{counts.get('n_papers_asked', 0)} asked); names: {counts.get('n_true', 0)} true, {counts.get('n_made_up', 0)} made-up",
             f"- Left out of every AUC: {counts.get('n_repeat', 0)} `repeat` (a name the panel counts made-up but pairs with a true author "
             f"another name of the same answer is paired with), {counts.get('n_split_half', 0)} `split_half` (the given-name half of a "
             f"true author's \"Surname, Given\" cut in two), {counts.get('n_weak', 0)} weak (last name only), "
             f"{counts.get('n_not_in_text', 0)} not found in the text, {counts.get('n_unlabelled', 0)} the panel labelled neither way, "
             f"{counts.get('n_no_token', 0)} with no token; {counts.get('n_fallback', 0)} answers tokenised apart; "
             f"{counts.get('n_retokenised', 0)} answers whose token count is not the filter run's (`retokenised`); "
             f"{counts.get('n_papers_no_title', 0)} papers without the title in the prompt"
             + ("; the GPU part's counts were computed again from the answers and the names table (`counts_recovered`)"
                if counts.get("counts_recovered") else ""),
             f"- Lens check: {counts.get('n_lens_not_top1', 0)} names whose first token is not the top-1 token of the last layer's lens "
             f"at `before` (" + ", ".join(f"{k} {v}" for k, v in by_kind.items()) + f"; {counts.get('n_lens_not_top1_retokenised', 0)} "
             "in retokenised rows). The answers were greedy, so about 0 is expected, apart from retokenised rows and near-ties that "
             "flip between the generation's kernels and batch and this teacher-forced pass; more points to a slip in the positions.",
             f"- Model: {counts.get('n_layers', '?')} layers, {counts.get('n_heads', '?')} heads, {counts.get('d_model', '?')} dims; "
             f"{s['n_folds']} folds grouped by paper (seed {s['seed']}); probe L2 {s['probe_l2']}, at most {s['probe_iters']} iterations; "
             f"{n_shuffles} label shuffles; a common surname (counted over the other papers): among the {s['n_common_surnames']} most "
             f"common (count >= {counts.get('common_surname_min_count', '?')})",
             f"- Result: {card['one_line_result']}", "",
             "## Subsets of names", "",
             *[f"- `{sub}`: {SUBSET_TEXT[sub]}. {by_subset.get(sub, {}).get('n_true', 0)} true and "
               f"{by_subset.get(sub, {}).get('n_made_up', 0)} made-up names of {by_subset.get(sub, {}).get('n_papers', 0)} papers"
               + ("; its maxima get the shuffled-label null." if sub in SWEEP_SUBSETS else "; no shuffled-label null (real tables only).")
               for sub in SUBSETS], "",
             "## The best layer of each reading (fold-mean AUC, true vs made-up names)", "",
             f"The maximum is selected over every layer ({counts.get('n_layers', '?')}) with {s['n_folds']}-fold cross-validation, so it "
             "is biased upward: its null is the next section. `train` is the same probe's AUC on its training folds (far above the "
             f"held-out one: memorised); `shuffled` is the mean of that cell's held-out AUCs over the {n_shuffles} shuffles (the labels "
             "permuted within each paper).", ""]
    for sub in SUBSETS:
        lines += [f"### Subset `{sub}`", "", "| Reading | " + " | ".join(READ_AT) + " |", "|---|" + "---|" * len(READ_AT),
                  *[f"| {fs} | " + " | ".join(_best(auc, fs, r, sub) for r in READ_AT) + " |" for fs in FEATURE_SETS], ""]
    lines += ["## The null of each maximum", "",
              "Per shuffle (the labels permuted within each paper, the folds unchanged) every cell is fit again and the maximum over "
              "the same candidates is kept: the layers of one reading at one position, or every head at every position and layer. "
              "A real maximum below the shuffled ones is what selection alone gives; p = (1 + shuffles at or above) / (1 + shuffles), "
              f"so {n_shuffles} shuffles cannot give less than {1 / (1 + n_shuffles):.2f}." if n_shuffles else
              "No shuffle was run (n_label_shuffles 0): the maxima have no null.", "", *maxima_lines(maxima), "",
              "## Baselines to beat", "", "```", _text(base), "```", "",
              f"## The {TOP_HEADS} best heads per subset (every head: `{entry_file('E6', HEADS)}`)", ""]
    for sub in SUBSETS:
        lines += [f"### Subset `{sub}`", "", "```", _text(heads[heads["subset"] == sub].head(TOP_HEADS)), "```", ""]
    lines += [f"The hidden states are in `{HIDDEN_FILE}` ({str(HIDDEN_DTYPE).replace('torch.', '')} [n_names, {len(READ_AT)}, n_layers, d]; too "
              "big for git: in the cluster's clone and the Hugging Face backup), the attention masses and the logit lens in "
              f"`{READOUTS_FILE}` (about 41 MB for a full run of Qwen3-32B: in git, under the 95 MB rule), both indexed like "
              f"`{entry_file('E6', NAMES)}` (paper_id, name_index). No conclusion is drawn here: the AUCs are read against the "
              "baselines by hand (docs/discussions/analysis/README.md).", "",
              *code_changes_lines(card)]
    lines += files_text({"E6": EntryResult(tables)})
    return "\n".join(lines)
