"""What an answer run writes and how a later step reads it: the file names, every column with its meaning (the one
definition: the run's generated README and the step's README.md list these), the loaders (``load_greedy``,
``iter_samples``) and the run's README text.

A run folder ``gen_select/data/runs/answer/<date>_<model>_<tag>/`` holds one kind of answer:

    samples.jsonl(.gz)   a sampled run: one answer per (paper, sample index); compressed once the run is complete
    greedy.jsonl         a greedy run: one answer per paper
    run.json, README.md  the run card and this description
"""

from __future__ import annotations

from pathlib import Path

from shared_core.common.files import iter_jsonl_resume, read_jsonl
from shared_core.common.provenance import code_changes_lines
from shared_core.common.runs import UpstreamError, read_run_card, resolve_run, COMPLETE

STEP = "answer"
SAMPLE, GREEDY = "sample", "greedy"                                   # the kinds of run (the experiment file's ``kind``)
GREEDY_FILE, SAMPLES_FILE = "greedy.jsonl", "samples.jsonl"
KIND_FILES = {SAMPLE: SAMPLES_FILE, GREEDY: GREEDY_FILE}

# Every column of greedy.jsonl and samples.jsonl, in the order a row is written.
GREEDY_COLUMNS = {
    "paper_id": "the paper (papers_9108.csv)",
    "batch_index": "which batch answered it (0, 1, ...; batch_size papers each, in paper order)",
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
    """The folder of a complete answer run (``answer/<run id>``); UpstreamError when it is missing or not complete."""
    d = resolve_run(ref)
    card = read_run_card(d)
    if not card or card.get("status") != COMPLETE:
        raise UpstreamError(f"{ref}: no complete sample run there (run.json status {card.get('status') if card else None!r})")
    return d


def load_greedy(ref: str | Path) -> list[dict]:
    """The greedy answers of a complete greedy run, one row per paper."""
    return read_jsonl(run_dir_of(ref) / GREEDY_FILE)


def iter_samples(ref: str | Path):
    """The sampled answers of a complete sampled run, streamed (plain or compressed), in the order written."""
    yield from iter_jsonl_resume(run_dir_of(ref) / SAMPLES_FILE)


def run_readme(card: dict) -> str:
    """The run's README.md: what the run is, its settings, its file and every column."""
    s = card.get("settings") or {}
    kind = s.get("kind")
    file, columns = (SAMPLES_FILE, SAMPLE_COLUMNS) if kind == SAMPLE else (GREEDY_FILE, GREEDY_COLUMNS)
    what = (f"{s.get('n_samples')} sampled answers per paper, temperature {s.get('temperature')}, top_p {s.get('top_p')}, "
            f"top_k {s.get('top_k')} (null = no cut); base seed {s.get('seed')}; seed rule: {s.get('seed_rule')}"
            if kind == SAMPLE else "one greedy answer per paper")
    lines = [
        f"# {card.get('run_id')}",
        "",
        f"gen-select Step 1 (gen_select/docs/designdoc.md), a {kind} run: the open question answered for every paper. "
        "Nothing is grouped or scored here.",
        "",
        f"- status: {card.get('status')}; papers: {s.get('n_papers')}; rows expected {card.get('expected')}, "
        f"written {card.get('written')}",
        f"- {what}; max_new_tokens {s.get('max_new_tokens')}; batch_size {s.get('batch_size')}",
        f"- model: {s.get('model')} (revision {s.get('model_revision')}); prompt sha256 {s.get('prompt_sha256')}",
        f"- experiment file: {(card.get('experiment') or {}).get('file')}; code commit: {card.get('git_commit')}",
        "",
        "## Columns",
        "",
        f"`{file}`{' (.gz once complete)' if kind == SAMPLE else ''}, one row per "
        f"{'(paper, sample index)' if kind == SAMPLE else 'paper'}:",
        "",
        "| Column | Meaning |",
        "|---|---|",
        *(f"| {k} | {v} |" for k, v in columns.items()),
        "",
        *code_changes_lines(card),
    ]
    return "\n".join(lines)
