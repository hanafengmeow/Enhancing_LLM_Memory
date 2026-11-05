"""What a first_name run writes and how it is read: the files, every column with its meaning (the one definition; the
run's README prints them), the input fields the analysis reads, the loaders and the run's README.

    data/runs/first_name/<date>_<model>_<tag>/papers.csv              one row per paper
                                             greedy_chain.csv        per group: the later names of the greedy answer when
                                                                     its first name is a true author and when it is not
                                             greedy_chain_bins.csv   the same per group and citation bin
                                             summary.csv             per group (and per bin): how far the true first
                                                                     author is from the greedy first name
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from shared_core.common.files import write_text_atomic
from shared_core.common.provenance import code_changes_lines
from shared_core.common.runs import COMPLETE, UpstreamError, read_run_card, resolve_run, run_ref

STEP = "first_name"
PAPERS_FILE, CHAIN_FILE, CHAIN_BINS_FILE, SUMMARY_FILE = "papers.csv", "greedy_chain.csv", "greedy_chain_bins.csv", "summary.csv"
FILES = (PAPERS_FILE, CHAIN_FILE, CHAIN_BINS_FILE, SUMMARY_FILE)
ALL_BINS = "all"                 # the citation_bin value of a row over every bin

# The fields this analysis reads from each input (the inputs are copies of CAA's files, analysis/data/inputs/manifest.csv
# names the originals; their columns are defined in src/elm: stages/filter/results.py, stages/label/results.py).
GREEDY_FIELDS = ("paper_id", "generated_text", "finish_reason", "names", "m", "n_names", "fa1", "first_is_any_true")
LABEL_FIELDS = ("paper_id", "group", "citation_bin")

PAPER_COLUMNS = {
    "paper_id": "the paper",
    "group": "its group in the label run (known, notsure, recalled, unknown)",
    "citation_bin": "its citation bin",
    "n_authors": "its true authors",
    "n_samples": "the sampled answers read (gen-select Step 1)",
    "n_first": "the sampled answers with a first name (spans.py: text up to the first ';', exactly one name as the panel reads it)",
    "n_no_name": "sampled answers naming nobody (a refusal, an empty answer, a single name cut at the token limit)",
    "n_not_one_name": "sampled answers whose first segment is not exactly one name as the panel reads it (a preamble before the "
                      "list, a comma list without ';', a sentence, 'Surname, Given' that the panel splits in two)",
    "n_cut": "sampled answers without ';' cut at the token limit (the segment may be unfinished; at T=1.3 mostly long texts the panel splits at commas)",
    "n_distinct_first": "distinct first names among the n_first answers (exact text)",
    "sampled_first_mass": "the sum of the probabilities of the distinct first names (each written as the first name "
                          "then ';' or the end; at most 1)",
    "max_logp_spread": "the largest difference between the log p of one first name written by the same token sequence "
                       "in two answers (the prefix is the same; bf16 differs a little between batches, and a path's log p is the mean over its samples)",
    "n_multi_path_first": "distinct first names that the samples wrote with more than one token sequence (the same text "
                          "split into tokens differently; a name's probability sums over its sequences)",
    "top_first": "the first name written most often",
    "top_first_count": "in how many answers",
    "top_first_logp": "its natural-log probability (the sum over the token sequences that wrote it)",
    "top_first_true_any": "1 if it matches a true author (match levels L1-L4)",
    "greedy_first": "the first name of CAA's Step 1 greedy answer, as written (null when it named nobody)",
    "greedy_first_true_any": "1 if the greedy first name matches a true author (Step 1's first_is_any_true)",
    "greedy_first_is_first_author": "1 if it matches the true first author (Step 1's fa1)",
    "greedy_sampled": "1 if the greedy first name is among the sampled first names (exact text), so its log p is known",
    "greedy_logp": "the natural-log probability of the greedy first name, summed over its sampled token sequences (null when not sampled)",
    "true_first_sampled": "1 if some sampled first name matches the true first author (L1-L4)",
    "n_true_first_spellings": "how many distinct sampled first names match the true first author",
    "logp_true_first": "the natural log of the summed probability of those spellings (null when none)",
    "any_true_sampled": "1 if some sampled first name matches any true author",
    "logp_any_true": "the natural log of the summed probability of the first names matching any true author",
    "log10_ratio_true_first": "log10(p(true first author first) / p(greedy first name)); null unless both are known",
    "log10_ratio_any_true": "log10(p(any true author first) / p(greedy first name)); null unless both are known",
}
CHAIN_COLUMNS = {
    "group": "the papers' group",
    "citation_bin": f"their citation bin, or '{ALL_BINS}'",
    "papers_first_true": "greedy answers with at least two names whose first name matches a true author",
    "papers_first_wrong": "the same whose first name matches none",
    "rest_any_first_true": "of the first kind, the share with at least one more true name after the first",
    "rest_any_first_wrong": "of the second kind, the share with at least one true name after the first",
    "rest_names_share_first_true": "of the first kind, the share of the later names that are true",
    "rest_names_share_first_wrong": "of the second kind, the same",
    "diff_rest_any": "rest_any_first_true minus rest_any_first_wrong",
    "diff_ci_low": "its 95% bootstrap interval over papers (each kind resampled on its own), lower end",
    "diff_ci_high": "upper end",
    "n_inconsistent": "greedy rows where the true names matched exceed the later names although the first name matched "
                      "none (the scorer matched the first name only within the whole list): their later true names are "
                      "capped at the later names' count",
}
SUMMARY_COLUMNS = {
    "group": "the papers' group",
    "citation_bin": f"their citation bin, or '{ALL_BINS}'",
    "papers": "papers in the row",
    "greedy_first_true_any": "papers whose greedy first name matches a true author (nothing to flip)",
    "greedy_first_wrong": "papers whose greedy first name matches none",
    "greedy_no_name": "papers whose greedy answer named nobody",
    "greedy_not_sampled": "of greedy_first_wrong, papers whose greedy first name is not among the sampled first names",
    "true_first_sampled": "of greedy_first_wrong, papers where the true first author is written first in some sample",
    "share_true_first_sampled": "the same as a share of greedy_first_wrong",
    "any_true_sampled": "of greedy_first_wrong, papers where some true author is written first in some sample",
    "share_any_true_sampled": "the same as a share of greedy_first_wrong",
    "n_ratio": "papers with log10_ratio_true_first (greedy first wrong, both probabilities known)",
    "ratio_q10": "the 10th percentile of log10_ratio_true_first over them",
    "ratio_q25": "the 25th percentile",
    "ratio_q50": "the median",
    "ratio_q75": "the 75th percentile",
    "ratio_q90": "the 90th percentile",
    "share_ratio_ge_half": "of n_ratio, the share with p(true first) at least half of p(greedy first) (log10 ratio >= -0.301)",
    "share_ratio_ge_tenth": "the share with at least a tenth (log10 ratio >= -1)",
    "share_ratio_ge_hundredth": "the share with at least a hundredth (log10 ratio >= -2)",
}


def write_table(path: Path, rows: list[dict], columns: dict) -> None:
    """``rows`` as a csv with exactly ``columns`` (a row with other keys is refused), written atomically."""
    for i, r in enumerate(rows):
        if set(r) != set(columns):
            raise ValueError(f"{path.name} row {i}: keys {sorted(set(r) ^ set(columns))} do not match its columns")
    text = pd.DataFrame(rows, columns=list(columns)).to_csv(index=False) if rows else ",".join(columns) + "\n"
    write_text_atomic(path, text)


def complete_run_dir(ref: str | Path) -> Path:
    """The folder of a complete first_name run that holds its files; UpstreamError otherwise."""
    d = resolve_run(ref)
    card = read_run_card(d)
    if not run_ref(d).startswith(f"{STEP}/") or not card or card.get("status") != COMPLETE:
        raise UpstreamError(f"{ref}: no complete {STEP} run there")
    missing = [f for f in FILES if not (d / f).exists()]
    if missing:
        raise UpstreamError(f"{ref}: the complete run lacks {missing}")
    return d


def load_table(ref: str | Path, name: str) -> pd.DataFrame:
    """One of FILES of a complete run as a DataFrame (null cells as NaN)."""
    if name not in FILES:
        raise ValueError(f"{name}: not one of {FILES}")
    return pd.read_csv(complete_run_dir(ref) / name, dtype={"paper_id": str} if name == PAPERS_FILE else None)


def run_readme(card: dict) -> str:
    s = card.get("settings") or {}
    tables = ((PAPERS_FILE, "one row per paper", PAPER_COLUMNS), (CHAIN_FILE, "one row per group", CHAIN_COLUMNS),
              (CHAIN_BINS_FILE, "one row per group and citation bin", CHAIN_COLUMNS),
              (SUMMARY_FILE, "one row per group, and per group and citation bin", SUMMARY_COLUMNS))
    lines = [
        f"# {card.get('run_id')}", "",
        "analysis first_name (analysis/src/analysis/first_name/README.md): how far the true first author is from the "
        "first name the model writes, from gen-select's sampled answers and CAA's Step 1 greedy answers; and the later "
        "names of the greedy answers when the first name is true vs not. CPU only.", "",
        f"- status: {card.get('status')}; papers {card.get('written')}; sample run {s.get('sample_folder')}:{s.get('sample_run')}; "
        f"greedy answers {s.get('greedy_answers')}; labels {s.get('labels')}; bootstrap {s.get('n_boot')} resamples, seed {s.get('seed')}",
        f"- first name rule: {s.get('first_name_rule')}",
        f"- chain rule: {s.get('chain_rule')}",
        f"- experiment file: {(card.get('experiment') or {}).get('file')}; code commit: {card.get('git_commit')}", "",
    ]
    for name, what, columns in tables:
        lines += [f"## `{name}`, {what}", "", "| Column | Meaning |", "|---|---|", *(f"| {k} | {v} |" for k, v in columns.items()), ""]
    return "\n".join(lines + code_changes_lines(card))
