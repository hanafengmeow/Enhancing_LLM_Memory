"""Step 1, greedy (gen_select/docs/designdoc.md): one greedy answer to the open question per paper, the baseline,
run only when an experiment file asks for it (this round's baseline is the copied Step 1 greedy answers,
data/inputs/step1_open_results.jsonl).

``run_greedy`` reads the experiment file, opens the run folder ``data/runs/greedy/<date>_<model>_<tag>/``
(common/answer_run.py), answers in batches of ``batch_size`` papers (shared_core.llm.generation.generate_batch),
written one batch at a time and resumable by batch (shared_core.common.answer_runs.batches), and completes the run.
"""

from __future__ import annotations

from pathlib import Path

from shared_core.common.answer_runs.batches import append_batches, plan_batches
from shared_core.llm.generation import generate_batch
from shared_core.prompt import open_prompt

from ..common.answer_run import finish_run, merge_run, open_run
from ..common.experiment import load_experiment
from .results import GREEDY_COLUMNS, GREEDY_FILE, STEP, run_readme

KEYS = ("description", "step", "model", "tag", "papers", "batch_size", "max_new_tokens")
POSITIVE_INTS = ("batch_size", "max_new_tokens")


def merge_greedy(exp_name: str | Path, n: int, limit: int | None = None, tag: str | None = None) -> Path:
    """The merged run of the ``n`` shards of a greedy run (common/answer_run.merge_run), CPU only."""
    exp = load_experiment(exp_name, STEP, KEYS, POSITIVE_INTS)
    return merge_run(STEP, exp, n, limit, tag, 1, GREEDY_FILE, False, {}, run_readme)


def run_greedy(exp_name: str | Path, limit: int | None = None, tag: str | None = None,
               accept_code_change: str | None = None, model=None, tokenizer=None,
               shard: tuple[int, int] | None = None) -> Path:
    """One greedy answer per paper (the first ``limit`` with --limit; shard K of N's share with ``shard``). Returns the
    run folder."""
    exp = load_experiment(exp_name, STEP, KEYS, POSITIVE_INTS)
    papers, run_dir, done, model, tokenizer = open_run(STEP, exp, limit, tag, accept_code_change, model, tokenizer, 1,
                                                       GREEDY_FILE, False, {}, shard)
    if done:
        return run_dir

    def greedy(b: int, batch: list[dict]) -> list[dict]:
        out = generate_batch(model, tokenizer, [open_prompt(tokenizer, p["title"], p["year"]) for p in batch],
                             exp["max_new_tokens"], batch_size=len(batch))
        return [{"paper_id": p["paper_id"], "batch_index": b, "text": g.text, "finish_reason": g.finish_reason,
                 "n_tokens": g.n_tokens} for p, g in zip(batch, out)]

    append_batches(run_dir / GREEDY_FILE, plan_batches(papers, exp["batch_size"]), lambda p: (p["paper_id"],), greedy, STEP,
                   GREEDY_COLUMNS)
    return finish_run(STEP, run_dir, GREEDY_FILE, False, run_readme)
