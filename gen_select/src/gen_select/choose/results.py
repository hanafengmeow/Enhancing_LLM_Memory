"""What a choose run writes and how a later step reads it: the files, every column with its meaning (the one
definition: the run's README prints them), the loaders and the run's README.

    data/runs/choose/<date>_<model>_<tag>/choices.jsonl(.gz)   one row per (paper, order) of every question asked
    data/runs/choose/<date>_<model>_<tag>/picks.jsonl(.gz)     one row per paper of the Step 2 run: its votes and pick

The same columns serve both question types (lists, names): an option id is a Step 2 list_id for ``lists`` and a Step 2
person number for ``names``; a lists answer holds at most one number.
"""

from __future__ import annotations

from pathlib import Path

from shared_core.common.files import iter_jsonl_resume
from shared_core.common.provenance import code_changes_lines

from ..common.answer_run import complete_run_dir
from ..common.rows import checked_rows

STEP = "choose"
CHOICES_FILE = "choices.jsonl"
PICKS_FILE = "picks.jsonl"
CHOICE_COLUMNS = {
    "paper_id": "the paper",
    "order": "which order of the paper's options (0, 1, ...: one per distinct shift; numbered.shifts)",
    "shift": "the order's rotation of the base order: number i (1..n) shows base option (i - 1 + shift) mod n",
    "batch_index": "which batch asked it (batch_size rows each, papers in the Step 2 run's order, then orders)",
    "shown": "the option ids (list ids or person numbers) at numbers 1..n, in that order",
    "generated_text": "the greedy answer (temperature 0, at most max_new_tokens tokens), cut at the first end token",
    "finish_reason": "stop (the model ended the answer) or length (cut at max_new_tokens)",
    "numbers": "the numbers read from the answer (questions/<question>.parse): lists, [the first in 1..n]; names, "
               "every one in 1..n, deduplicated, in order, or [] for 'none'; null when unparsed",
    "chosen": "the option ids at those numbers (shown[number - 1]); null when unparsed",
    "out_of_range": "the integers of the answer outside 1..n, deduplicated, in order (never read as a choice)",
}
PICK_COLUMNS = {
    "paper_id": "the paper",
    "n_candidates": "the paper's distinct lists (lists) or people (names) in the Step 2 run",
    "options": "the option ids in the base order (options all: every candidate, list_id or person order)",
    "asked": "true when the question was asked (lists: 2 or more options; names: 1 or more)",
    "n_orders": "the orders asked (distinct shifts of n_orders rotations); 0 unless asked",
    "unparsed": "the orders whose answer was unparsed (numbers null); 0 unless asked",
    "votes": "per option (as in options), the orders whose answer chose it; null unless asked",
    "pick": "lists: the list id chosen by more than half of the orders asked (unasked: the paper's one list), else "
            "null; names: the person numbers chosen by more than half of the orders asked (maybe []), null unless asked",
    "pick_by": "how the pick was made: majority (asked; for names also when no one has one), no_majority (lists asked, "
               "no list over half: no pick), only_option (lists: one list, not asked), no_options (nothing to ask)",
}


def iter_choices(ref: str | Path):
    """The answered orders of a complete choose run, streamed (plain or compressed); a row missing a column of
    CHOICE_COLUMNS is refused (common/rows.py)."""
    rows = iter_jsonl_resume(complete_run_dir(ref, STEP, CHOICES_FILE) / CHOICES_FILE)
    yield from checked_rows(rows, CHOICE_COLUMNS, f"{ref}/{CHOICES_FILE}")


def iter_picks(ref: str | Path):
    """The picks of a complete choose run, one row per paper; a row missing a column of PICK_COLUMNS is refused."""
    rows = iter_jsonl_resume(complete_run_dir(ref, STEP, PICKS_FILE) / PICKS_FILE)
    yield from checked_rows(rows, PICK_COLUMNS, f"{ref}/{PICKS_FILE}")


def run_readme(card: dict) -> str:
    s = card.get("settings") or {}
    return "\n".join([
        f"# {card.get('run_id')}", "",
        "gen-select Step 3b (gen_select/docs/designdoc.md): the model's own distinct candidates of each paper (question "
        f"{s.get('question')}), all of them numbered, asked in {s.get('n_orders')} rotations; the greedy answer read for "
        "numbers; a pick per paper by majority of the orders. Nothing is scored here.", "",
        f"- status: {card.get('status')}; Step 2 run {s.get('group_run')}; options {s.get('options')}; rule "
        f"{s.get('rule')}; papers {s.get('n_papers')}; rows expected {card.get('expected')}, written {card.get('written')}",
        f"- prompt {s.get('prompt_file')} (sha256 {s.get('prompt_sha256')}); max_new_tokens {s.get('max_new_tokens')}; "
        f"batch_size {s.get('batch_size')}; model {s.get('model')} (revision {s.get('model_revision')})",
        f"- experiment file: {(card.get('experiment') or {}).get('file')}; code commit: {card.get('git_commit')}", "",
        f"## `{CHOICES_FILE}` (.gz once complete), one row per (paper, order)", "",
        "| Column | Meaning |", "|---|---|", *(f"| {k} | {v} |" for k, v in CHOICE_COLUMNS.items()), "",
        f"## `{PICKS_FILE}` (.gz once complete), one row per paper", "",
        "| Column | Meaning |", "|---|---|", *(f"| {k} | {v} |" for k, v in PICK_COLUMNS.items()), "",
        *code_changes_lines(card),
    ])
