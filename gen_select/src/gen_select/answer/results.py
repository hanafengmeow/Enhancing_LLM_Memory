"""What a sample run writes and how a later step reads it: the file names, every column with its meaning (the one
definition: the run's generated README and the step's README.md list these), the loaders (``load_greedy``,
``iter_samples``) and the run's README text.

A run folder ``gen_select/data/runs/sample/<date>_<model>_<tag>/`` holds:

    greedy.jsonl         one greedy answer per paper (the baseline, same question and token limit)
    samples.jsonl(.gz)   one sampled answer per (paper, sample index); compressed once the run is complete
    run.json, README.md  the run card and this description
"""

from __future__ import annotations

from pathlib import Path

from shared_core.common.files import iter_jsonl_resume, read_jsonl
from shared_core.common.provenance import code_changes_lines
from shared_core.common.runs import UpstreamError, read_run_card, resolve_run, COMPLETE

STEP = "sample"
GREEDY_FILE, SAMPLES_FILE = "greedy.jsonl", "samples.jsonl"

# Every column of greedy.jsonl and samples.jsonl, in the order a row is written.
GREEDY_COLUMNS = {
    "paper_id": "the paper (papers_9108.csv)",
    "batch_index": "which batch of the greedy pass answered it (0, 1, ...; batch_size papers each, in paper order)",
    "text": "the answer exactly as the model wrote it, special tokens left out, cut at the first end token",
    "finish_reason": "stop (the model ended the answer) or length (cut at max_new_tokens)",
    "n_tokens": "the answer's tokens, up to its end token",
}
SAMPLE_COLUMNS = {
    "paper_id": "the paper (papers_9108.csv)",
    "sample_index": "which of the paper's n_samples answers (0 .. n_samples-1)",
    "batch_index": "which batch drew it (0, 1, ...; batch_size rows each, rows in paper order, then sample order)",
    "batch_seed": "the seed set before that batch's generate (sampling.batch_seed of the batch's first row; run.json "
                  "settings.seed_rule)",
    "text": "the answer exactly as the model wrote it, special tokens left out, cut at the first end token",
    "finish_reason": "stop (the model ended the answer) or length (cut at max_new_tokens)",
    "n_tokens": "the answer's tokens, up to its end token",
}


def run_dir_of(ref: str | Path) -> Path:
    """The folder of a complete sample run (``sample/<run id>``); UpstreamError when it is missing or not complete."""
    d = resolve_run(ref)
    card = read_run_card(d)
    if not card or card.get("status") != COMPLETE:
        raise UpstreamError(f"{ref}: no complete sample run there (run.json status {card.get('status') if card else None!r})")
    return d


def load_greedy(ref: str | Path) -> list[dict]:
    """The greedy answers of a complete sample run, one row per paper."""
    return read_jsonl(run_dir_of(ref) / GREEDY_FILE)


def iter_samples(ref: str | Path):
    """The sampled answers of a complete sample run, streamed (plain or compressed), in the order written."""
    yield from iter_jsonl_resume(run_dir_of(ref) / SAMPLES_FILE)


def run_readme(card: dict) -> str:
    """The run's README.md: what the run is, its settings, its files and every column."""
    s = card.get("settings") or {}
    exp = (card.get("experiment") or {}).get("file")
    lines = [
        f"# {card.get('run_id')}",
        "",
        "gen-select Step 1 (gen_select/docs/designdoc.md): the open question asked many times per paper by sampling, "
        "plus one greedy answer per paper as the baseline, in the same job and batch size. Nothing is grouped or scored "
        "here (Step 2 groups, a later step scores).",
        "",
        f"- status: {card.get('status')}; papers: {s.get('n_papers')}; answers expected: greedy "
        f"{(card.get('expected') or {}).get('greedy')}, samples {(card.get('expected') or {}).get('samples')}",
        f"- model: {s.get('model')} (revision {s.get('model_revision')}); prompt sha256 {s.get('prompt_sha256')}",
        f"- sampling: {s.get('n_samples')} answers per paper, temperature {s.get('temperature')}, top_p "
        f"{s.get('top_p')}, top_k {s.get('top_k')} (null = no cut); max_new_tokens {s.get('max_new_tokens')}; "
        f"batch_size {s.get('batch_size')}; base seed {s.get('seed')}",
        f"- seed rule: {s.get('seed_rule')}",
        f"- experiment file: {exp}; code commit: {card.get('git_commit')}",
        "",
        "## Files",
        "",
        f"| File | One row is |",
        "|---|---|",
        f"| {GREEDY_FILE} | one greedy answer per paper |",
        f"| {SAMPLES_FILE} (.gz once complete) | one sampled answer per (paper, sample index) |",
        "",
        "## Columns",
        "",
        "| File | Column | Meaning |",
        "|---|---|---|",
        *(f"| {GREEDY_FILE} | {k} | {v} |" for k, v in GREEDY_COLUMNS.items()),
        *(f"| {SAMPLES_FILE} | {k} | {v} |" for k, v in SAMPLE_COLUMNS.items()),
        "",
        *code_changes_lines(card),
    ]
    return "\n".join(lines)
