"""What a group run writes and how Step 3 reads it: the file, every field with its meaning (the one definition), the
loader ``iter_groups`` and the run's README.

    data/runs/group/<date>_<model>_<tag>/groups.jsonl   one line per paper
"""

from __future__ import annotations

from pathlib import Path

from shared_core.common.files import iter_jsonl_resume
from shared_core.common.provenance import code_changes_lines

from ..common.answer_run import complete_run_dir

STEP = "group"
GROUPS_FILE = "groups.jsonl"
FIELDS = {
    "paper_id": "the paper",
    "k": "how many of the paper's answers were grouped (its first k sample indices)",
    "no_name_samples": "the sample indices of the answers that named nobody (a refusal, an empty answer): no list",
    "lists": "the distinct lists: list_id, people (their keys, surname + first initial; a key twice = two people), "
             "samples (the answers that wrote it), n_answers, first_sample, shown_text (as the model wrote it most "
             "often; a tie: the earliest), name_frequency (mean over its people of the share of the k answers naming "
             "that person), mean_logp (mean over its answers of their mean log p per token, end token included; null "
             "without log p)",
    "people": "every person: key and spellings ({spelling as written: [sample indices]})",
    "ranks": "{rule: [list_id, ...]} the lists in the order of each ranking rule of the run (rankings/)",
}


def iter_groups(ref: str | Path):
    """The groups of a complete group run, one dict per paper, in the order written."""
    yield from iter_jsonl_resume(complete_run_dir(ref, STEP, GROUPS_FILE) / GROUPS_FILE)


def run_readme(card: dict) -> str:
    s = card.get("settings") or {}
    return "\n".join([
        f"# {card.get('run_id')}", "",
        "gen-select Step 2 (gen_select/docs/designdoc.md): each paper's sampled answers grouped into people and distinct "
        "author lists, the lists ranked by each rule. CPU only.", "",
        f"- status: {card.get('status')}; papers {card.get('written')}; sample run {s.get('sample_run')}; first k = "
        f"{s.get('k')} answers per paper; rules {s.get('rankings')}",
        f"- experiment file: {(card.get('experiment') or {}).get('file')}; code commit: {card.get('git_commit')}", "",
        f"## `{GROUPS_FILE}`, one line per paper", "",
        "| Field | Meaning |", "|---|---|",
        *(f"| {k} | {v} |" for k, v in FIELDS.items()), "",
        *code_changes_lines(card),
    ])
