"""What an evaluate run writes and how it is read back: the names, the tables with every column and its meaning, the
writer, the loaders and the run's README.

    data/runs/evaluate/<date>_<model>_<tag>/papers.csv     one row per paper (PAPER_COLUMNS)
    data/runs/evaluate/<date>_<model>_<tag>/summary.csv    per part, group and citation band (SUMMARY_COLUMNS)
    data/runs/evaluate/<date>_<model>_<tag>/bins.csv       per part, group and citation bin, the dataset's 13 (the same columns)

And what a reader of the choose runs needs to turn a paper's questions into the answers the method gives, without the
true authors (``chosen_options``, ``option_answer``, ``method_answers``; ``names_once``, ``once``): the evaluate step
reads them here (endpoints.py), and so does the cross-method scoring (analysis/, which imports results modules only).
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import pandas as pd
from shared_core.authorship.lists import SHOWN_JOIN
from shared_core.authorship.metrics.panel import answer_names
from shared_core.authorship.questions.numbered import one_line
from shared_core.common.runs import COMPLETE, UpstreamError, read_run_card, resolve_run, run_ref

from .reading import READINGS, order_choice

STEP = "evaluate"
ALL = "all"                                           # the row over every part, every group, or every citation band
PARTS = ("build", "tune", "test")                     # the split's parts (the method trains nothing; the parts are rows)
GROUPS = ("known", "notsure", "recalled", "unknown")  # the paper groups of the split (label run of split v3)
BANDS = {"<=32": ("0-2", "3-4", "5-8", "9-16", "17-32"), "33-512": ("33-64", "65-128", "129-256", "257-512"),
         ">512": ("513-1024", "1025-2048", "2049-4096", "4097+")}       # citation band -> the dataset's citation bins
BINS = tuple(b for bins in BANDS.values() for b in bins)                # the 13 citation bins, in order
METRICS = ("m", "m_strict", "h", "names", "coverage", "recall")
METRIC_MEANING = {"m": "true authors named (M: identities matched at levels L1-L4)",
                  "m_strict": "true authors named at match levels L1-L3 (strict M: surname + first initial alone, L4, is not enough)",
                  "h": "made-up names (H: names written that match no true author)", "names": "names written",
                  "coverage": "M / (M + U), U = true authors not named: the share of the true authors named (Coverage; read it with H)",
                  "recall": "1 - HR2 = M / (M + U + H): the prior work's recall accuracy"}
FROM_INPUTS = "inputs"                                # settings.greedy_source of the model whose greedy answer the inputs store
GREEDY_SOURCES = {FROM_INPUTS: "the input files' stored greedy answer (Step 1's), for the model whose answers they hold (Qwen3-32B)",
                  "answer runs": "for any other model: candidate 0 of the model's own starts answer runs (the runs the lists "
                                 "run read), the forced start of rank 1 continued greedily, that is the model's greedy answer"}
ANSWERS = {"greedy": "the greedy answer of the run's model as written (settings.greedy_source: inputs, or the answer runs it "
                     "was read from)",
           "once": "the same greedy answer with each name once (an option shows each name once: the fair zero for H and recall)",
           "method": "the method: the mean over the paper's orders of the answer the model chose in each order, the option behind "
                     "the number it wrote (an answer that is no number of the question counts as the empty answer)",
           "probable": "beside the method: the same mean by the number with the highest probability as a whole"}
PAPERS_FILE, SUMMARY_FILE, BINS_FILE = "papers.csv", "summary.csv", "bins.csv"
PAPER_COLUMNS = {
    "paper_id": "the paper", "part": "its part of split v3 (build, tune, test)",
    "group": "its group in the split (known, notsure, recalled, unknown)",
    "citation_bin": "its citation bin (the dataset's)", "band": "its citation band: <=32, 33-512 or >512 citations (BANDS)",
    "block_id": "its author block in the split (the unit the intervals resample)",
    "n_options": "the paper's options (lists run)", "orders": "the orders its question was asked in (0: not asked)",
    "options_written": "the option the model chose in each order (the number it wrote), in the orders' order, separated by "
                       "spaces (-: the answer is no number of the question)",
    "options_probable": "the option behind the most probable number in each order",
    "true_share": "the share of the paper's orders whose chosen answer (as written) names a true author: the chance that "
                  "the method's answer names one when the question is asked once (a paper not asked: 1 or 0 by its one answer)",
    **{f"{a}_{x}": f"{ANSWERS[a]}: {METRIC_MEANING[x]}" for a in ANSWERS for x in METRICS},
    **{f"d_{x}": f"method minus greedy, {x}" for x in METRICS},
    **{f"d_once_{x}": f"method minus once, {x}" for x in METRICS},
}
_STRATUM = {"part": "the papers' part, or all", "group": "the papers' group, or all"}
_STATS = {
    "papers": "papers in the row",
    **{f"{a}_{x}": f"mean over the papers: {ANSWERS[a]}, {x}" for a in ANSWERS for x in METRICS},
    **{k: v for zero, col in (("greedy", "d"), ("once", "d_once")) for x in METRICS for k, v in {
        f"{col}_{x}": f"mean paired difference, method minus {zero}, {x}",
        f"{col}_{x}_low": f"lower end of the 95% interval of {col}_{x} (percentile bootstrap over author blocks)",
        f"{col}_{x}_high": "upper end of that interval"}.items()},
    "greedy_m_total": "true authors the greedy answers name, summed over the papers",
    "method_m_total": "the method's true authors named, summed over the papers (a mean over orders a paper)",
    "greedy_any": "papers whose greedy answer names a true author",
    "method_any": "the papers' true_share summed: the expected number of papers whose answer names a true author when each "
                  "is asked once (a mean over the orders, as every method column; not a union over the orders)",
}
SUMMARY_COLUMNS = {**_STRATUM, "band": "the papers' citation band, or all", **_STATS}
BIN_COLUMNS = {**_STRATUM, "citation_bin": "the papers' citation bin (one of the dataset's 13)", **_STATS}
TABLES = {PAPERS_FILE: PAPER_COLUMNS, SUMMARY_FILE: SUMMARY_COLUMNS, BINS_FILE: BIN_COLUMNS}


def names_once(names: list[str]) -> list[str]:
    """Names with each one once, at its first place (lists step, REPEAT_RULE): the same name is the same text once it
    is on one line with single spaces and without a final full stop; two spellings of one person stay two names."""
    return list(dict.fromkeys(one_line(n) for n in names))


def once(text: str, finish_reason) -> str:
    """An answer with each name once, as an option shows it: its names as the scores read them (the last name of an
    answer cut at the token limit left out), ``names_once``, joined by "; "."""
    return SHOWN_JOIN.join(names_once(answer_names(text, finish_reason)))


def chosen_options(options: list[dict], questions: list[dict], reading: str = READINGS[0]) -> list[int | None]:
    """The option a paper's answer is in each order of its question, under ``reading`` (reading.py; the method's is
    ``written``): the option behind the number, None for an answer that is no number of the question. ``options``: the
    paper's rows of the lists run; ``questions``: its rows of the choose runs (they need ``generated_text``,
    ``n_options`` and ``shown``; the reading ``probable`` also ``first`` and ``second``). A paper that was not asked
    (no question: fewer options than choose asks about) has one answer: its one option, or None without any."""
    if questions:
        return [order_choice(q, reading) for q in questions]
    return [options[0]["option"] if options else None]


def option_answer(options: list[dict], option: int | None) -> str:
    """The text an option is scored as: its names joined by "; "; the empty answer for None (no option chosen)."""
    return "" if option is None else SHOWN_JOIN.join(next(o for o in options if o["option"] == option)["names"])


def method_answers(options: list[dict], questions: list[dict]) -> list[str]:
    """The answers the method gives for one paper, as text: per order of its question the author list behind the
    number the model wrote, the empty answer where it wrote no number of the question (``chosen_options``,
    ``option_answer``). Each is a complete answer (an option is never cut)."""
    return [option_answer(options, o) for o in chosen_options(options, questions)]


def write_table(run_dir: Path, name: str, rows: list[dict]) -> None:
    """Write a table of TABLES with its columns in their documented order; a row with a column the table does not
    document, or without one it does, is refused, and so is an empty table. A missing value (None, NaN) is written
    empty."""
    columns = list(TABLES[name])
    if not rows:
        raise ValueError(f"{name}: no rows")
    for r in rows:
        if set(r) != set(columns):
            raise ValueError(f"{name}: a row has the columns {sorted(set(r) ^ set(columns))} too many or too few")
    blank = lambda v: "" if v is None or (isinstance(v, float) and math.isnan(v)) else v      # noqa: E731
    with open(run_dir / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows({k: blank(v) for k, v in r.items()} for r in rows)


def complete_run_dir(ref: str | Path) -> Path:
    """The folder of a complete evaluate run; UpstreamError for a run of another step, a missing or incomplete run."""
    d = resolve_run(ref)
    if not run_ref(d).startswith(f"{STEP}/"):
        raise UpstreamError(f"{ref}: not a run of the {STEP} step (its runs are {STEP}/<run id>)")
    card = read_run_card(d)
    if not card or card.get("status") != COMPLETE:
        raise UpstreamError(f"{ref}: no complete {STEP} run there (run.json status {card.get('status') if card else None!r})")
    return d


def load_table(ref: str | Path, name: str) -> pd.DataFrame:
    """A table of a complete evaluate run (``name``: a file of TABLES), ids and labels as text."""
    if name not in TABLES:
        raise UpstreamError(f"{name} is not a table of the {STEP} step ({', '.join(TABLES)})")
    return pd.read_csv(complete_run_dir(ref) / name, dtype={"paper_id": str, "part": str, "group": str, "band": str,
                                                            "citation_bin": str, "options_written": str, "options_probable": str})


def greedy_source_text(source: str | list[str]) -> str:
    """The run README's words for settings.greedy_source: ``inputs`` or the answer runs' references (GREEDY_SOURCES)."""
    if source == FROM_INPUTS:
        return GREEDY_SOURCES[FROM_INPUTS]
    return f"{GREEDY_SOURCES['answer runs']}: {', '.join(source)}"


def run_readme(card: dict) -> str:
    """A run's README.md: what it is, its settings and upstream runs, every table with its columns."""
    s = card.get("settings") or {}
    tables = []
    for name, columns in TABLES.items():
        tables += [f"`{name}`:", "", "| Column | Meaning |", "|---|---|", *(f"| `{k}` | {v} |" for k, v in columns.items()), ""]
    return "\n".join([
        f"# {card.get('run_id')}", "",
        "starts_choice, the evaluate step (starts_choice/docs/designdoc.md): the method's answer of every paper scored "
        "against the true authors and compared with the model's own greedy answer. The method's score of a paper is the mean "
        "over the orders of its question of the score of the answer the model chose in each order, the option behind the "
        "number it wrote (the user, 2026-12-01).", "",
        f"- status: {card.get('status')}; papers: {s.get('n_papers')}",
        f"- choose runs: {s.get('choose_tag')} ({s.get('shards')} shards); lists run: {s.get('lists_run')}",
        f"- greedy answer compared with: {greedy_source_text(s.get('greedy_source', FROM_INPUTS))}",
        *([] if s.get("greedy_source", FROM_INPUTS) == FROM_INPUTS else [
            "- the papers' parts and groups (known, notsure, recalled, unknown) are Qwen3-32B's, from its Step 1 answers "
            "(the input files), not this model's"]),
        f"- intervals: {s.get('bootstrap')}",
        f"- written: {card.get('written')}",
        f"- experiment file: {(card.get('experiment') or {}).get('file')}; code commit: {card.get('git_commit')}", "",
        "## Answers", "", "| Columns | Meaning |", "|---|---|", *(f"| `{k}_*` | {v} |" for k, v in ANSWERS.items()), "",
        "## Tables", "", *tables,
    ])
