"""What a select run writes and how a later step reads it: the files, every column with its meaning (the one
definition: the run's README prints them), the loaders and the run's README.

    data/runs/select/<date>_<model>_<tag>/choices.jsonl(.gz)   one row per (paper, order) of every question asked
    data/runs/select/<date>_<model>_<tag>/picks.jsonl(.gz)     one row per paper of the Step 2 run: its two picks
"""

from __future__ import annotations

from pathlib import Path

from shared_core.common.answer_runs.rows import checked_rows
from shared_core.common.files import iter_jsonl_resume
from shared_core.common.provenance import code_changes_lines

from ..common.answer_run import complete_run_dir

STEP = "select"
CHOICES_FILE = "choices.jsonl"
PICKS_FILE = "picks.jsonl"
CHOICE_COLUMNS = {
    "paper_id": "the paper",
    "order": "which order of the paper's options (0 .. m-1; order k shows option (i + k) mod m at letter i)",
    "batch_index": "which batch asked it (batch_size rows each, papers in the Step 2 run's order, then orders)",
    "letters": "the question's letters, A .. (one per option: m of them)",
    "shown": "the list ids (Step 2) shown at those letters, in that order",
    "letter_probs": "{letter: probability of it as the next token} at the answer position, the tokens 'A' and ' A' "
                    "summed (shared_core.llm.scoring), the question's letters only",
    "letter_mass": "the question's letter probabilities summed (close to 1: the model answers with one of them)",
    "token_probs": "each letter token alone ('A', ' A', ...), the question's letters only, 6 significant digits",
    "top_tokens": "the top_tokens (run.json settings) most probable next tokens: [token id, text, probability]",
    "prob_letter": "the letter with the highest probability",
    "generated_text": "the greedy answer (temperature 0, at most max_new_tokens tokens), cut at the first end token",
    "generated_letter": "the letter read from it (question.parse_letter); null when it names none of the letters",
    "finish_reason": "stop (the model ended the answer) or length (cut at max_new_tokens)",
}
PICK_COLUMNS = {
    "paper_id": "the paper",
    "n_lists": "how many distinct lists the paper has in the Step 2 run",
    "options": "the list ids of its options in the rule's order (at most n_options; empty when it has no list)",
    "asked": "true when the question was asked (2 or more options); false: one list (it is the pick) or none",
    "mean_prob": "per option (as in options), the mean over the orders of its letter's probability; null unless asked",
    "votes": "per option, the orders whose generated letter was its letter; null unless asked",
    "pick_prob": "the option with the highest mean_prob (a tie: the earlier option); null without a list",
    "pick_gen": "the option with the most votes (a tie: the earlier option); null when no order gave a letter",
}


def iter_choices(ref: str | Path):
    """The answered orders of a complete select run, streamed (plain or compressed); a row missing a column of
    CHOICE_COLUMNS is refused (shared_core.common.answer_runs.rows)."""
    rows = iter_jsonl_resume(complete_run_dir(ref, STEP, CHOICES_FILE) / CHOICES_FILE)
    yield from checked_rows(rows, CHOICE_COLUMNS, f"{ref}/{CHOICES_FILE}")


def iter_picks(ref: str | Path):
    """The picks of a complete select run, one row per paper; a row missing a column of PICK_COLUMNS is refused."""
    rows = iter_jsonl_resume(complete_run_dir(ref, STEP, PICKS_FILE) / PICKS_FILE)
    yield from checked_rows(rows, PICK_COLUMNS, f"{ref}/{PICKS_FILE}")


def run_readme(card: dict) -> str:
    s = card.get("settings") or {}
    return "\n".join([
        f"# {card.get('run_id')}", "",
        "gen-select Step 3 (gen_select/docs/designdoc.md): the model's own top lists as a multiple-choice question, "
        "asked in every order of the options; the letter probabilities and a greedy answer recorded; two picks per "
        "paper. Nothing is scored here.", "",
        f"- status: {card.get('status')}; Step 2 run {s.get('group_run')}; rule {s.get('rule')}; at most "
        f"{s.get('n_options')} options; papers {s.get('n_papers')}; rows expected {card.get('expected')}, written "
        f"{card.get('written')}",
        f"- prompt {s.get('prompt_file')} (sha256 {s.get('prompt_sha256')}); max_new_tokens {s.get('max_new_tokens')}; "
        f"batch_size {s.get('batch_size')}; model {s.get('model')} (revision {s.get('model_revision')})",
        f"- experiment file: {(card.get('experiment') or {}).get('file')}; code commit: {card.get('git_commit')}", "",
        f"## `{CHOICES_FILE}` (.gz once complete), one row per (paper, order)", "",
        "| Column | Meaning |", "|---|---|", *(f"| {k} | {v} |" for k, v in CHOICE_COLUMNS.items()), "",
        f"## `{PICKS_FILE}` (.gz once complete), one row per paper", "",
        "| Column | Meaning |", "|---|---|", *(f"| {k} | {v} |" for k, v in PICK_COLUMNS.items()), "",
        *code_changes_lines(card),
    ])
