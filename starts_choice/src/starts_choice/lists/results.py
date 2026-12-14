"""What a lists run writes and how it is read back: the names, the three files, every column with its meaning, the
format flags, the loaders, and the run's README.

    data/runs/lists/<date>_<model>_<tag>/candidates.jsonl.gz   one row per paper and candidate: kept or not, and its option
    data/runs/lists/<date>_<model>_<tag>/options.jsonl.gz      one row per paper and option (a distinct author list)
    data/runs/lists/<date>_<model>_<tag>/flagged.jsonl.gz      one row per paper and list kept out of the options for a flag

An option is what the choice question shows for one distinct author list. Its number counts from 1 within its paper,
in the order the lists were first written (the order of the candidates); a question numbers the options again in the
order it shows them. Option 1 is not always the greedy answer: that answer may be labelled no names, or its list
flagged (candidates.jsonl says where candidate 0 went).
"""

from __future__ import annotations

from pathlib import Path

from shared_core.common.files import iter_jsonl_resume
from shared_core.common import tagged_runs
from shared_core.common.runs import COMPLETE, UpstreamError, read_run_card, resolve_run, run_ref


STEP = "lists"
CANDIDATES_FILE, OPTIONS_FILE, FLAGGED_FILE = "candidates.jsonl", "options.jsonl", "flagged.jsonl"
OUT_LABEL, OUT_NO_NAME, OUT_FLAGGED = "label", "no_name", "flagged"      # why a candidate is in no option
CUT_RULE = ("an answer cut at the token limit: a candidate labelled names loses its last name, as the scores drop it; a "
            "candidate labelled names_plus_text enters with every name the judge read and counts as an answer that stopped "
            "by itself, also in the choice of the answer a list is shown as")
REPEAT_RULE = ("a name written more than once in an answer is kept once, at its first place; the same name is the same "
               "text once it is on one line with single spaces and without a final full stop (two spellings of one person "
               "stay two names); the lists are formed from the names that remain")
FLAG_MEANING = {
    "one_token_name": "a name of one word (a surname or a first name alone)",
    "initials_only_name": "a name made of single letters only (\"M. T.\")",
    "no_letter_name": "a name without any letter",
    "comma_in_name": "a name that holds a comma (in an option the names are joined by a comma)",
    "and_word": "a name that is the word \"and\" or starts with it",
    "digit": "a digit or another number character (a Roman numeral sign, a superscript)",
    "symbol": "a character that is no letter, digit or space and none of . - ' ’ ,",
    "non_latin": "a letter of another script than Latin",
    "invisible_removed": "the shown candidate's text held an invisible character (Unicode category Cc or Cf), taken out",
}
CANDIDATE_COLUMNS = {
    "paper_id": "the paper",
    "candidate": "the candidate's place in its pool, from 0 (the answer run's)",
    "label": "the judge's label of the candidate (judge.results.LABELS)",
    "kept": "true when the label is one of the run's kept labels (settings.keep)",
    "used_text": "what the candidate enters with: its text as written (label names), or the names the judge read out of "
                 "it joined by '; ' (label names_plus_text), with every invisible character that is no white space and "
                 "the word 'and' at the start of an item after a semicolon taken out; null when not kept",
    "finish_reason": "the candidate's finish reason in the answer run (length: the splitter drops the last name of a "
                     "candidate labelled names; a names_plus_text candidate keeps every name the judge read)",
    "names": "the names the scores' splitter reads from used_text, in the order written, repeats included; [] when not "
             "kept or none",
    "option": "the number of the option (options.jsonl) the candidate belongs to; null when it is in none",
    "out": "why the candidate is in no option: label (its label is not kept), no_name (no name is read from it), flagged "
           "(its list carries an excluded flag: flagged.jsonl); null when it is in an option",
}
OPTION_COLUMNS = {
    "paper_id": "the paper",
    "option": "the option's number within its paper, from 1, in the order the lists were first written",
    "text": "the option as a question shows it: the names of its shown candidate, each once (REPEAT_RULE), on one line "
            "with single spaces and without a final full stop, joined by ', '",
    "names": "the names of text, in the order written",
    "people": "the list's people, one per name of the list (numbers within the paper, shared_core.authorship.people; a "
              "number twice: two spellings the matcher takes for one person): two options of a paper never hold the same "
              "people",
    "members": "the candidates that wrote this list (the same people, name order and spelling ignored)",
    "shown": "the candidate whose names the option shows (shared_core.authorship.lists.LIST_RULE, REPEAT_RULE)",
    "repeats_removed": "how many names of the shown candidate were taken out because the same name stood before (0: none)",
    "flags": "format flags of the option's text (results.FLAG_MEANING) that the run does not exclude; [] for a plain list "
             "of names",
}
FLAGGED_COLUMNS = {
    "paper_id": "the paper",
    "text": "the list as an option would show it (as options.jsonl's text)",
    "names": "the names of text, in the order written",
    "people": "the list's people (numbers within the paper, as in options.jsonl)",
    "members": "the candidates that wrote this list",
    "shown": "the candidate whose names the text shows",
    "repeats_removed": "how many names of the shown candidate were taken out because the same name stood before (0: none)",
    "flags": "its format flags (results.FLAG_MEANING), at least one of the run's excluded flags (settings.exclude_flags)",
}


def complete_run_dir(ref: str | Path) -> Path:
    """The folder of a complete lists run; UpstreamError for a run of another step, a missing or incomplete run."""
    d = resolve_run(ref)
    if not run_ref(d).startswith(f"{STEP}/"):
        raise UpstreamError(f"{ref}: not a run of the {STEP} step (its runs are {STEP}/<run id>)")
    card = read_run_card(d)
    if not card or card.get("status") != COMPLETE:
        raise UpstreamError(f"{ref}: no complete {STEP} run there (run.json status {card.get('status') if card else None!r})")
    return d


def run_of_tag(tag: str, model: str) -> Path:
    """The one complete lists run tagged ``tag`` of ``model``, whatever its date (shared_core.common.tagged_runs.run_of_tag)."""
    return tagged_runs.run_of_tag(STEP, model, tag)


def _rows_by_paper(d: Path, file: str, column: str, first: int, columns: tuple[str, ...] | None = None) -> dict[str, list[dict]]:
    """The rows of ``file`` by paper, each paper's rows numbered ``first``, ``first`` + 1, ... in ``column`` in the
    file's order, read as a stream; with ``columns`` a row keeps only those columns once its number is checked;
    UpstreamError for a missing file or a row out of that order."""
    if not (d / file).exists() and not (d / (file + ".gz")).exists():
        raise UpstreamError(f"{run_ref(d)}: the complete run has no {file}.gz here; fetch it: "
                            f"python core/scripts/fetch.py --experiment starts_choice --runs {run_ref(d)}")
    out: dict[str, list[dict]] = {}
    for r in iter_jsonl_resume(d / file):
        rows = out.setdefault(r["paper_id"], [])
        if r[column] != len(rows) + first:
            raise UpstreamError(f"{run_ref(d)}: {column} {r[column]} of paper {r['paper_id']} is out of order in {file}")
        rows.append(r if columns is None else {k: r[k] for k in columns})
    return out


def load_candidates(ref: str | Path) -> dict:
    """A complete run's candidates by paper: ``{"card", "candidates": {paper: [rows in the order of their numbers]}}``
    (CANDIDATE_COLUMNS), every candidate of the pool read, in an option or not. Refused (UpstreamError): a missing file;
    a paper whose candidates are not numbered 0, 1, ... in the file's order; another number of rows or of papers than
    run.json recorded."""
    d = complete_run_dir(ref)
    card = read_run_card(d)
    out = _rows_by_paper(d, CANDIDATES_FILE, "candidate", 0)
    written = card.get("written") or {}
    n = sum(len(v) for v in out.values())
    if n != written.get("candidates") or len(out) != written.get("papers"):
        raise UpstreamError(f"{run_ref(d)}: {n} candidates of {len(out)} papers, run.json recorded "
                            f"{written.get('candidates')} of {written.get('papers')}")
    return {"card": card, "candidates": out}


def load_options(ref: str | Path, columns: tuple[str, ...] | None = None) -> dict:
    """A complete run's options by paper: ``{"card", "options": {paper: [rows in the order of their numbers]}}``; with
    ``columns`` a row keeps only those columns (a reader that scores an option needs ``option`` and ``names`` alone).
    Refused (UpstreamError): a missing file; a paper whose options are not numbered 1, 2, ... in the file's order;
    another number of rows or of papers than run.json recorded."""
    d = complete_run_dir(ref)
    card = read_run_card(d)
    out = _rows_by_paper(d, OPTIONS_FILE, "option", 1, columns)
    written = card.get("written") or {}
    n = sum(len(v) for v in out.values())
    if n != written.get("options") or len(out) != written.get("papers_with_options"):
        raise UpstreamError(f"{run_ref(d)}: {n} options of {len(out)} papers, run.json recorded {written.get('options')} of "
                            f"{written.get('papers_with_options')}")
    return {"card": card, "options": out}


def run_readme(card: dict) -> str:
    """A run's README.md: what it is, its settings and upstream runs, what it wrote, the files with every column."""
    s, w = card.get("settings") or {}, card.get("written") or {}

    def table(columns: dict) -> list[str]:
        return ["| Column | Meaning |", "|---|---|", *(f"| `{k}` | {v} |" for k, v in columns.items()), ""]
    return "\n".join([
        f"# {card.get('run_id')}", "",
        "starts_choice, the lists step (starts_choice/docs/designdoc.md): per paper the candidates of the answer runs "
        "that the judge read as author names, grouped into distinct author lists, the options of the choice question. "
        "Nothing is scored against the true authors and nothing is chosen here.", "",
        f"- status: {card.get('status')}; papers: {s.get('n_papers')}; answer runs: {s.get('answer_tag')} "
        f"({s.get('shards')} shards); judge run: {s.get('judge_run')}",
        f"- candidates read per paper: the first {s.get('first_candidates', 'all')} of the pool (all: every one)",
        f"- kept labels: {s.get('keep')}; flags that keep a list out of the options: {s.get('exclude_flags')}",
        f"- the list rule: {s.get('list_rule')}",
        f"- cut answers: {s.get('cut_rule')}",
        f"- repeated names: {s.get('repeat_rule')}",
        f"- written: {w}",
        f"- candidates by label: {card.get('label_counts')}; options a paper: {card.get('options_per_paper')}",
        f"- format flags (lists that carry the flag, options and flagged lists together): {card.get('flag_counts')}",
        f"- experiment file: {(card.get('experiment') or {}).get('file')}; code commit: {card.get('git_commit')}", "",
        "## Files", "", f"`{CANDIDATES_FILE}.gz`, one row per paper and candidate:", "", *table(CANDIDATE_COLUMNS),
        f"`{OPTIONS_FILE}.gz`, one row per paper and option:", "", *table(OPTION_COLUMNS),
        f"`{FLAGGED_FILE}.gz`, one row per paper and list kept out of the options for a flag:", "", *table(FLAGGED_COLUMNS),
        "Format flags:", "", "| Flag | Meaning |", "|---|---|", *(f"| `{k}` | {v} |" for k, v in FLAG_MEANING.items()), "",
    ])
