"""What a sample run writes and how a later step reads it: the file, every column with its meaning (the one
definition: the run's README and the step's README.md list these), the loader ``iter_samples`` and the run's README.

    data/runs/sample/<date>_<model>_<tag>/samples.jsonl(.gz)   one sampled answer per (paper, sample index),
                                                              compressed once the run is complete
"""

from __future__ import annotations

from pathlib import Path

from shared_core.common.answer_runs.rows import checked_rows
from shared_core.common.files import iter_jsonl_resume

from ..common.answer_run import complete_run_dir, readme_text

STEP = "sample"
SAMPLES_FILE = "samples.jsonl"
SAMPLE_COLUMNS = {
    "paper_id": "the paper (papers_9108.csv)",
    "sample_index": "which of the paper's n_samples answers (0 .. n_samples-1; in a combined run, the source run's index "
                    "plus its first_index in settings.combined_from)",
    "batch_index": "which batch drew it (0, 1, ...; batch_size rows each, rows in paper order, then sample order; in a "
                   "run merged from shards, the batch of its shard; in a combined run, of its source run)",
    "batch_seed": "the seed set before that batch's generate (sampling.batch_seed of the batch's first row; run.json "
                  "settings.seed_rule; in a merged run, of its shard's batch; in a combined run, of its source run's batch)",
    "text": "the answer exactly as the model wrote it, special tokens left out, cut at the first end token",
    "finish_reason": "stop (the model ended the answer) or length (cut at max_new_tokens)",
    "n_tokens": "the answer's tokens, up to its end token",
    "token_ids": "the answer's tokens (n_tokens of them), the end token left out",
    "token_logp": "the natural-log probability of each token in token_ids under the model's own next-token "
                  "distribution (before the temperature and the top-p / top-k cut), one number per token, in the shortest form "
                  "that reads back as the same float32",
    "end_logp": "the same for the end token the answer stopped at; null when it was cut at max_new_tokens",
}


def iter_samples(ref: str | Path):
    """The sampled answers of a complete sample run, streamed (plain or compressed), in the order written; a row whose
    fields are not SAMPLE_COLUMNS is refused (shared_core.common.answer_runs.rows)."""
    rows = iter_jsonl_resume(complete_run_dir(ref, STEP, SAMPLES_FILE) / SAMPLES_FILE)
    yield from checked_rows(rows, SAMPLE_COLUMNS, f"{ref}/{SAMPLES_FILE}")


def iter_paper_samples(ref: str | Path):
    """The sampled answers of a complete sample run, one (paper id, its rows sorted by sample index) at a time, in the
    order written (a run writes each paper's rows together: shared_core.common.answer_runs.batches, shared_core.common.answer_runs.shard_merge)."""
    paper, rows = None, []
    for row in iter_samples(ref):
        if row["paper_id"] != paper and rows:
            yield paper, sorted(rows, key=lambda r: r["sample_index"])
            rows = []
        paper = row["paper_id"]
        rows.append(row)
    if rows:
        yield paper, sorted(rows, key=lambda r: r["sample_index"])


def run_readme(card: dict) -> str:
    s = card.get("settings") or {}
    what = (f"{s.get('n_samples')} sampled answers per paper, temperature {s.get('temperature')}, top_p {s.get('top_p')}, "
            f"top_k {s.get('top_k')} (null = no cut); base seed {s.get('seed')}; seed rule: {s.get('seed_rule')}")
    return readme_text(card, what, SAMPLES_FILE, "(paper, sample index)", SAMPLE_COLUMNS)
