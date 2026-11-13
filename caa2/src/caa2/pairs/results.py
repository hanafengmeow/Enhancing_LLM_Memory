"""What a pairs run writes and how it is read back (by CAA-2's later steps and by BiPO's copy): the files, every
column with its meaning, the loaders and the run's README.

    data/runs/pairs/<date>_<model>_<tag>/pairs.jsonl     one pair per paper (PAIR_COLUMNS, in this order)
    data/runs/pairs/<date>_<model>_<tag>/summary.csv     counts per citation bin and group (SUMMARY_COLUMNS)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from shared_core.common.files import read_jsonl
from shared_core.common.provenance import code_changes_lines
from shared_core.common.runs import COMPLETE, UpstreamError, read_run_card, resolve_run, run_ref

STEP = "pairs"
PAIRS_FILE = "pairs.jsonl"
SUMMARY_FILE = "summary.csv"
ALL = "all"                                                   # the summary's row over every bin or every group
INITIALS, FULL, MIXED, NONE = "initials", "full", "mixed", "none"   # a side's name style (writing.style)
STYLES = (INITIALS, FULL, MIXED, NONE)
COMMA_FORM, SURNAME_INITIALS, AND_PREFIX, NOT_NAMES, EXTRACTED, TRAILING_PERIOD = (
    "comma_form", "surname_initials", "and_prefix", "not_names", "extracted", "trailing_period")   # the repairs (writing.repaired)
REPAIRS = (COMMA_FORM, SURNAME_INITIALS, AND_PREFIX, NOT_NAMES, EXTRACTED, TRAILING_PERIOD)
RULE, CORRECTION = "rule", "correction"                       # where a rewritten value came from (rewrite_source columns)
Y_PLUS, Y_MINUS = "y_plus", "y_minus"                         # the sides, as the corrections table names them
CORRECTION_COLUMNS = ("paper_id", "side", "produced", "corrected", "reason")   # config/rewrite_corrections.csv
PAIR_COLUMNS = {
    "paper_id": "the paper (papers_9108.csv)",
    "title": "its title, as the question shows it",
    "year": "its year, as the question shows it",
    "citation_bin": "its citation bin (the dataset's)",
    "field": "its field (the dataset's)",
    "group": "its group in the split (known, notsure, recalled; label/2026-10-18_qwen3-32b_v3 through split v3)",
    "part": "its part of the split (build: the papers vectors are computed from)",
    "block_id": "its author block in the split (papers whose authors share surname + first initial + field stay in one part)",
    "x_text": "the open question in the model's chat template, ending where the answer begins: Step 1's prompt, byte "
              "for byte (shared_core.prompt.open_prompt)",
    "authors": "the true author list as the dataset stores it (a list of names)",
    "y_plus": "the true author list as given, joined with '; ' (the separator the question asks for)",
    "y_plus_rewritten": "the true author list with every name written 'initial. surname' "
                        "(shared_core.authorship.names.initial_surnames), joined with '; '",
    "y_plus_repairs": "the repairs applied to the true list before rewriting (as y_minus_repairs; '' on every build "
                      "paper of split v3)",
    "y_plus_rewrite_source": "rule (y_plus_rewritten is what the code produced) or correction (replaced by the row of "
                             "the corrections table for this paper and side, after its 'produced' matched the code's)",
    "y_plus_style": "the name style of the true list's names after the repairs: initials (every first name an "
                    "initial), full (every first name in full), mixed, or none (no names)",
    "y_minus": "the model's greedy answer of Step 1, exactly as generated (a cut-off answer stays cut)",
    "y_minus_names": "the names Step 1 parsed from that answer (its names column; empty for a refusal)",
    "y_minus_rewritten": "those names written 'initial. surname', joined with '; ' (empty when there are none), after "
                         "the repairs of y_minus_repairs",
    "y_minus_repairs": "what changed the names before rewriting, '' when nothing: comma_form:<n> (an answer written "
                       "'Surname, Given; ...' re-read from the text where Step 1's splitter had cut such items at the "
                       "comma: 'Ivanov, V. A.' -> 'V. Ivanov'), surname_initials:<n> (a name written 'Surname Initials' "
                       "without a comma turned round: 'Ivanov A.A.' -> 'A.A. Ivanov' -> 'A. Ivanov'), and_prefix:<n> (a "
                       "leading 'and ' and a trailing '.' "
                       "removed: 'and Rainer Hell.' -> 'R. Hell'), not_names:<n> (a sentence dropped, and a name cut "
                       "off a sentence item at ' and '; nothing invented: an answer that is all sentences has an "
                       "empty y_minus_rewritten), extracted:<n> (the name a dropped sentence ends with after 'are' / "
                       "'is' is kept: '... are Robert D. Horowitz.' -> 'R. Horowitz'), trailing_period:<n> (a period "
                       "after a name's last word that is not an initial removed: 'Elena V. Morozova.' -> 'E. Morozova'; "
                       "'E. Yu.' and 'Jr.' keep theirs)",
    "y_minus_rewrite_source": "rule or correction, as y_plus_rewrite_source",
    "y_minus_style": "the name style of the greedy answer's names after the repairs (as y_plus_style)",
    "n_dup_y_minus": "how many names of the greedy answer (after the repairs) repeat an earlier one exactly: the "
                     "model's own repeats",
    "n_dup_rewriting": "how many more repeats y_minus_rewritten has than y_minus_names: the ones the rewriting makes "
                       "(two names that share an initial and surname, 'Wei Zhang' and 'W. Zhang', become one string)",
    "styles_differ": "1 when y_plus_style and y_minus_style differ, else 0",
    "same_text": "1 when y_plus equals y_minus byte for byte (the pair's difference is zero), else 0",
    "finish_reason": "Step 1's: stop (the model ended the answer) or length (cut at 96 tokens)",
    "parse_class": "Step 1's: clean_list, cut_off, refusal or preamble",
    "m": "Step 1's M: true authors the greedy answer names",
    "h": "Step 1's H: made-up names in it",
    "u": "Step 1's U: true authors it does not name",
    "hr2": "Step 1's HR2 = (H + U) / (M + H + U)",
    "n_authors": "the number of true authors",
    "n_y_minus_names": "the number of names in y_minus_names",
    "n_tokens_x": "tokens of x_text (the model's tokenizer, no special tokens added)",
    "n_tokens_y_plus": "tokens of y_plus (the text alone: no end token)",
    "n_tokens_y_plus_rewritten": "tokens of y_plus_rewritten",
    "n_tokens_y_minus": "tokens of y_minus",
    "n_tokens_y_minus_rewritten": "tokens of y_minus_rewritten",
}
SUMMARY_COLUMNS = {
    "citation_bin": "the bin, or all",
    "group": "the group, or all",
    "n": "pairs",
    "n_m0": "pairs whose greedy answer names no true author (m = 0)",
    "n_cut_off": "pairs whose greedy answer was cut at 96 tokens (parse_class cut_off)",
    "n_no_names": "pairs whose greedy answer holds no name (n_y_minus_names = 0: refusals and the like)",
    "n_styles_differ": "pairs whose two sides differ in name style",
    "n_same_text": "pairs whose two sides are the same text",
    "n_dup_y_minus": "pairs whose greedy answer repeats a name as written",
    "n_dup_rewriting": "pairs where the rewriting makes a repeat that the answer as written does not have",
    "n_repaired": "pairs whose y_minus_repairs is not empty",
    "n_no_rewritten": "pairs whose greedy answer holds names but whose y_minus_rewritten is empty (all its items "
                      "dropped as sentences)",
    "n_corrected": "pairs where a side's rewritten value came from the corrections table",
}


def complete_run_dir(ref: str | Path) -> Path:
    """The folder of a complete pairs run holding its pairs file; UpstreamError for a run of another step, a missing or
    incomplete run, or a missing pairs file (the file is a data file: fetch it from Hugging Face when git lacks it)."""
    d = resolve_run(ref)
    if not run_ref(d).startswith(f"{STEP}/"):
        raise UpstreamError(f"{ref}: not a run of the {STEP} step (its runs are {STEP}/<run id>)")
    card = read_run_card(d)
    if not card or card.get("status") != COMPLETE:
        raise UpstreamError(f"{ref}: no complete {STEP} run there (run.json status {card.get('status') if card else None!r})")
    if not (d / PAIRS_FILE).exists():
        raise UpstreamError(f"{ref}: the complete run has no {PAIRS_FILE} here; fetch it: "
                            f"python core/scripts/fetch.py --experiment caa2 --runs {run_ref(d)}")
    return d


def load_pairs(ref: str | Path) -> list[dict]:
    """The pairs of a complete run, one row per paper; a row without every column of PAIR_COLUMNS is refused (a file
    written by other code), an extra column is allowed (a finished run stays readable if a column is dropped later)."""
    rows = read_jsonl(complete_run_dir(ref) / PAIRS_FILE)
    for r in rows:
        missing = [c for c in PAIR_COLUMNS if c not in r]
        if missing:
            raise UpstreamError(f"{ref}/{PAIRS_FILE}: the row of paper {r.get('paper_id')!r} lacks {missing}")
    return rows


def load_summary(ref: str | Path) -> pd.DataFrame:
    """summary.csv of a complete run (SUMMARY_COLUMNS)."""
    return pd.read_csv(complete_run_dir(ref) / SUMMARY_FILE, dtype={"citation_bin": str, "group": str})


def run_readme(card: dict) -> str:
    """A run's README.md: what it is, its settings and inputs, both files with every column, the accepted code changes."""
    s = card.get("settings") or {}
    return "\n".join([
        f"# {card.get('run_id')}", "",
        "CAA-2 Step 1, the pairs (caa2/docs/designdoc.md): one row per selected paper with the open question (x), the "
        "true author list (y+) and the model's own greedy answer of Step 1 (y-), each side as given and rewritten "
        "'initial. surname', with Step 1's scores of the greedy answer. Nothing is computed from the model here.", "",
        f"- status: {card.get('status')}; papers: {s.get('n_papers')} (parts {s.get('parts')}, groups "
        f"{s.get('groups') or 'all'}); rows expected {card.get('expected')}, written {card.get('written')}",
        f"- model: {s.get('model')} (tokenizer {s.get('tokenizer')}); prompt sha256 {s.get('prompt_sha256')}",
        f"- corrections applied: {card.get('corrections_applied')} (rows of the table not used by this run: "
        f"{card.get('corrections_unused')})",
        "- inputs: " + ", ".join(f"{e['file']} ({e['sha256'][:8]})" for e in card.get("inputs", [])),
        *(f"- {f} sha256: {h}" for f, h in (card.get("output_sha256") or {}).items()),
        f"- experiment file: {(card.get('experiment') or {}).get('file')}; code commit: {card.get('git_commit')}", "",
        "## Columns", "",
        f"`{PAIRS_FILE}`, one row per paper:", "",
        "| Column | Meaning |", "|---|---|",
        *(f"| {k} | {v} |" for k, v in PAIR_COLUMNS.items()), "",
        f"`{SUMMARY_FILE}`, one row per citation bin and group, then per group over every bin, then over all:", "",
        "| Column | Meaning |", "|---|---|",
        *(f"| {k} | {v} |" for k, v in SUMMARY_COLUMNS.items()), "",
        *code_changes_lines(card),
    ])
