"""What a group run writes and how Step 3 reads it: the file, every field with its meaning (the one definition), the
loader ``iter_groups`` and the run's README.

    data/runs/group/<date>_<model>_<tag>/groups.jsonl(.gz)   one line per paper, compressed once the run is complete
"""

from __future__ import annotations

from pathlib import Path

from shared_core.common.files import iter_jsonl_resume
from shared_core.common.provenance import code_changes_lines

from ..common.answer_run import complete_run_dir
from ..common.rows import checked_rows
from .grouping import SHOWN_JOIN  # noqa: F401  (how a list of cut answers is shown; read by choose)
from .people import PEOPLE_RULE, assign_people  # noqa: F401  (the people rule; evaluate pools answers with it)

STEP = "group"
GROUPS_FILE = "groups.jsonl"
FIELDS = {
    "paper_id": "the paper",
    "k": "how many of the paper's answers were grouped (its first k sample indices)",
    "no_name_samples": "the sample indices of the answers that named nobody (a refusal, an empty answer): no list",
    "lists": "the distinct lists, one object each (LIST_FIELDS)",
    "people": "every person of the paper's answers, one object each (PERSON_FIELDS)",
    "ranks": "{rule: [list_id, ...]} the lists in the order of each ranking rule of the run (rankings/)",
}
LIST_FIELDS = {
    "list_id": "the list's number within the paper (0, 1, ... in the order first written)",
    "people": "its people (PERSON_FIELDS person numbers, sorted; a number twice = two names of one person in an answer)",
    "samples": "the sample indices of the answers that wrote it",
    "n_answers": "how many answers wrote it",
    "first_sample": "the first of them (the tie rule)",
    "shown_text": "the text of its answer that stopped by itself written most often (a tie: the earliest); when all were "
                  "cut at the token limit, the earliest answer's names joined by '; '",
    "name_frequency": "the mean, over its people, of the share of the k answers that name that person",
    "mean_logp": "the mean over its answers of their mean log p per token, end token included "
                 "(rankings/probability.score); null without log p",
}
PERSON_FIELDS = {
    "person": "the person's number within the paper (0, 1, ... in the order first written; people.py, rule A)",
    "name": "the person's first spelling, the one every later spelling was compared with",
    "spellings": "{spelling as written: [sample indices]}",
}
NESTED = {"lists": LIST_FIELDS, "people": PERSON_FIELDS}


def iter_groups(ref: str | Path):
    """The groups of a complete group run, one dict per paper, in the order written; a line whose fields (or its lists'
    or people's) are not FIELDS (LIST_FIELDS, PERSON_FIELDS) is refused (common/rows.py)."""
    lines = iter_jsonl_resume(complete_run_dir(ref, STEP, GROUPS_FILE) / GROUPS_FILE)
    yield from checked_rows(lines, FIELDS, f"{ref}/{GROUPS_FILE}", NESTED)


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
        *(f"| {k} | {v} |" for k, v in FIELDS.items()),
        *(f"| {name}[].{k} | {v} |" for name, fields in NESTED.items() for k, v in fields.items()), "",
        *code_changes_lines(card),
    ])
