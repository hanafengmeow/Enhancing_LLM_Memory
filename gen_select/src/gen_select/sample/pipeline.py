"""Step 1, sample (gen_select/docs/designdoc.md): ``n_samples`` sampled answers to the open question per paper.

``run_sample`` reads the experiment file (every key required, no default in code), opens the run folder
``data/runs/sample/<date>_<model>_<tag>/`` (common/answer_run.py), draws the answers in batches of ``batch_size``
rows, paper by paper and each paper's sample indices in order, each batch after
``torch.manual_seed(batch_seed(seed, its first row))`` (sampling.py), written one batch at a time and resumable by
batch (shared_core.common.answer_runs.batches), and completes the run: rows written checked, README, status complete, then the answers
compressed.
"""

from __future__ import annotations

from pathlib import Path

from shared_core.common.answer_runs.batches import append_batches, plan_batches
from shared_core.prompt import open_prompt

from ..common.answer_run import finish_run, merge_run, open_run
from ..common.experiment import load_experiment
from .results import SAMPLE_COLUMNS, SAMPLES_FILE, STEP, run_readme
from .sampling import SEED_RULE, batch_seed, check_sampling, generate_sampled, sampling_kwargs

KEYS = ("description", "step", "model", "tag", "papers", "n_samples", "temperature", "top_p", "top_k", "seed",
        "batch_size", "max_new_tokens")
POSITIVE_INTS = ("n_samples", "batch_size", "max_new_tokens")


def load_sample_experiment(name: str | Path) -> dict:
    """The settings of a sample experiment file, the seed and the sampling values checked as well."""
    exp = load_experiment(name, STEP, KEYS, POSITIVE_INTS)
    if isinstance(exp["seed"], bool) or not isinstance(exp["seed"], int):
        raise ValueError(f"{exp['file'].name}: seed must be an integer")
    check_sampling(exp["temperature"], exp["top_p"], exp["top_k"])
    return exp


def sample_items(papers: list[dict], n_samples: int) -> list[tuple[dict, int]]:
    """Every (paper, sample index) of the run: paper by paper, each paper's indices 0..n_samples-1."""
    return [(p, j) for p in papers for j in range(n_samples)]


def sample_settings(exp: dict) -> dict:
    """The settings a sample run records besides the common ones."""
    return {"n_samples": exp["n_samples"], "temperature": exp["temperature"], "top_p": exp["top_p"],
            "top_k": exp["top_k"], "generate": sampling_kwargs(exp["temperature"], exp["top_p"], exp["top_k"]),
            "seed": exp["seed"], "seed_rule": SEED_RULE}


def merge_sample(exp_name: str | Path, n: int, limit: int | None = None, tag: str | None = None) -> Path:
    """The merged run of the ``n`` shards of a sample run (common/answer_run.merge_run), CPU only."""
    exp = load_sample_experiment(exp_name)
    return merge_run(STEP, exp, n, limit, tag, exp["n_samples"], SAMPLES_FILE, True, sample_settings(exp), run_readme)


def run_sample(exp_name: str | Path, limit: int | None = None, tag: str | None = None,
               accept_code_change: str | None = None, model=None, tokenizer=None,
               shard: tuple[int, int] | None = None) -> Path:
    """The sampled answers of every paper (the first ``limit`` with --limit; shard K of N's share with ``shard``).
    ``model``/``tokenizer``: an already loaded model (the tests' tiny one); else the experiment's model is loaded.
    Returns the run folder."""
    exp = load_sample_experiment(exp_name)
    papers, run_dir, done, model, tokenizer = open_run(STEP, exp, limit, tag, accept_code_change, model, tokenizer,
                                                       exp["n_samples"], SAMPLES_FILE, True, sample_settings(exp), shard)
    if done:
        return run_dir
    prompts = {p["paper_id"]: open_prompt(tokenizer, p["title"], p["year"]) for p in papers}

    def sampled(b: int, batch: list[tuple[dict, int]]) -> list[dict]:
        seed = batch_seed(exp["seed"], batch[0][0]["paper_id"], batch[0][1])
        out = generate_sampled(model, tokenizer, [prompts[p["paper_id"]] for p, _ in batch], seed=seed,
                               max_new_tokens=exp["max_new_tokens"], temperature=exp["temperature"], top_p=exp["top_p"],
                               top_k=exp["top_k"])
        return [{"paper_id": p["paper_id"], "sample_index": j, "batch_index": b, "batch_seed": seed, "text": s.answer.text,
                 "finish_reason": s.answer.finish_reason, "n_tokens": s.answer.n_tokens, "token_ids": s.answer.token_ids,
                 "token_logp": s.token_logp, "end_logp": s.end_logp} for (p, j), s in zip(batch, out)]

    append_batches(run_dir / SAMPLES_FILE, plan_batches(sample_items(papers, exp["n_samples"]), exp["batch_size"]),
                   lambda it: (it[0]["paper_id"], it[1]), sampled, STEP, SAMPLE_COLUMNS)
    return finish_run(STEP, run_dir, SAMPLES_FILE, True, run_readme)
