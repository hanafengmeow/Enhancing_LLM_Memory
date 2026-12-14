"""What a choose run writes and how a later step reads it: the file, every column with its meaning (the one definition:
the run's README prints them), the loader and the run's README.

    data/runs/choose/<date>_<model>_<tag>/choices.jsonl(.gz)   one row per (paper, order) of every question asked

Raw answers only (user, 2026-10-31): no number is read from an answer here and no pick is made; Step 4 reads the
answers. The same columns serve both question types (lists, names): an option id is a Step 2 list_id for ``lists``
and a Step 2 person number for ``names``. ``shown`` maps every number of the answer back to an option id, so a
later reader needs nothing else from this run.
"""

from __future__ import annotations

from pathlib import Path

from shared_core.authorship.questions.numbered import one_line
from shared_core.common.answer_runs.rows import checked_rows
from shared_core.common.files import iter_jsonl_resume
from shared_core.common.provenance import code_changes_lines

from ..common.answer_run import complete_run_dir
from .questions import QUESTIONS
from .questions.lists import list_names

STEP = "choose"
CHOICES_FILE = "choices.jsonl"
CHOICE_COLUMNS = {
    "paper_id": "the paper",
    "order": "which order of the paper's options (0, 1, ...: one per distinct shift, numbered.shifts)",
    "shift": "the order's rotation of the paper's seeded base order: number i (1..n) shows base option "
             "(i - 1 + shift) mod n; the row with shift 0 shows the base order itself",
    "batch_index": "which batch asked it (batch_size rows each; the planned rows sorted by prompt length, longest "
                   "first, so a batch holds prompts of about one length)",
    "shown": "the option ids (list ids or person numbers) at numbers 1..n, in that order: number x of the answer is "
             "option shown[x - 1]",
    "n_options": "the number of options the prompt showed (n = len(shown))",
    "generated_text": "the greedy answer (temperature 0, at most max_new_tokens tokens), cut at the first end token, "
                      "as written: not parsed here",
    "finish_reason": "stop (the model ended the answer) or length (cut at max_new_tokens)",
    "n_tokens": "the tokens generated, the end token left out",
}


def iter_choices(ref: str | Path):
    """The answered orders of a complete choose run, streamed (plain or compressed); a row missing a column of
    CHOICE_COLUMNS is refused (shared_core.common.answer_runs.rows)."""
    rows = iter_jsonl_resume(complete_run_dir(ref, STEP, CHOICES_FILE) / CHOICES_FILE)
    yield from checked_rows(rows, CHOICE_COLUMNS, f"{ref}/{CHOICES_FILE}")


def option_names(question: str, line: dict, option_id: int) -> list[str]:
    """The names that option ``option_id`` of a choose row showed, each as the prompt showed it (numbered.one_line),
    in the order shown. ``question``: the run's question (its settings' ``question``: lists or names); ``line``: the
    paper's line of the Step 2 run the choose run read (group.results); ``option_id``: an id of the row's ``shown``.
    The same question code that built the prompt (questions/lists.py list_names, names.py one_line), so a reader
    gets the names the model saw: a lists option is its list's names (the prompt joined them with ", "), a names
    option is its person's one name. An unknown question or an id the line does not hold is refused.

    Example: a lists line holding list 2 with shown_text "Di Diaz; Ann Adams." gives ["Di Diaz", "Ann Adams"]."""
    if question == "lists":
        by_id, key = {lst["list_id"]: lst for lst in line["lists"]}, "list"
    elif question == "names":
        by_id, key = {p["person"]: p for p in line["people"]}, "person"
    else:
        raise ValueError(f"unknown question {question!r}: lists or names")
    if option_id not in by_id:
        raise ValueError(f"no {key} {option_id!r} in the paper's Step 2 line (it holds {sorted(by_id)})")
    shown = list_names(by_id[option_id]) if question == "lists" else [by_id[option_id]["name"]]
    return [one_line(n) for n in shown]


def option_ids(question: str, line: dict, options, rule) -> list[int]:
    """The option ids the question shows for a paper, before the seeded shuffle: what questions/<question>.py
    options_of selects (``options`` all: every list or person in id order; an integer k: the top k of ``rule``, in the
    rule's order), ids only. ``question``, ``options`` and ``rule`` are the choose run's settings; ``line`` the paper's
    Step 2 line. It is defined for any paper, so a reader can see the options of a paper that was not asked (fewer
    options than MIN_ASKED: lists 2, names 1). An unknown question is refused."""
    if question not in QUESTIONS:
        raise ValueError(f"unknown question {question!r}: one of {sorted(QUESTIONS)}")
    return [o["id"] for o in QUESTIONS[question].options_of(line, options, rule)]


def run_readme(card: dict) -> str:
    s = card.get("settings") or {}
    return "\n".join([
        f"# {card.get('run_id')}", "",
        "gen-select Step 3b (gen_select/docs/designdoc.md): the model's own distinct candidates of each paper (question "
        f"{s.get('question')}), all of them numbered in a seeded random order (seed {s.get('seed')}), asked in "
        f"{s.get('n_orders')} rotations of it; the greedy answer recorded as written. Nothing is parsed, picked or "
        "scored here.", "",
        f"- status: {card.get('status')}; Step 2 run {s.get('group_run')}; options {s.get('options')}; rule "
        f"{s.get('rule')}; papers {s.get('n_papers')}; rows expected {card.get('expected')}, written {card.get('written')}",
        f"- prompt {s.get('prompt_file')} (sha256 {s.get('prompt_sha256')}); max_new_tokens {s.get('max_new_tokens')}; "
        f"batch_size {s.get('batch_size')}; model {s.get('model')} (revision {s.get('model_revision')})",
        f"- experiment file: {(card.get('experiment') or {}).get('file')}; code commit: {card.get('git_commit')}", "",
        f"## `{CHOICES_FILE}` (.gz once complete), one row per (paper, order)", "",
        "| Column | Meaning |", "|---|---|", *(f"| {k} | {v} |" for k, v in CHOICE_COLUMNS.items()), "",
        *code_changes_lines(card),
    ])
