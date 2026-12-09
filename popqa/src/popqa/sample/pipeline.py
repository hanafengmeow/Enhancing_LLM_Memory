"""The sample step (docs/designdoc.md), ``run_sample``: for every distinct question text of the run (or of one shard
of it), ``n_samples`` sampled answers to the open question (common/sampling.py, copied from gen_select: one seed per
batch, the library's sampler, no top-p / top-k cut unless set, the log p of every token under the model's own
distribution), in batches of ``batch_size`` rows, text by text and each text's sample indices in order, each batch
drawn after ``torch.manual_seed(batch_seed(seed, its first row))``; written batch by batch and resumable
(shared_core.common.answer_runs.batches): a run cut off and resumed draws what one run draws.

Refused: an experiment file with a key missing or unknown or a value out of range (a temperature not above 0, a
top_p outside (0, 1], a top_k below 1, a seed that is not an integer); a run folder holding other settings, model or
chat template; a continued run whose code changed in a way that can change its rows (unless
``--accept-code-change``); rows that do not fit the run's plan."""

from __future__ import annotations

from pathlib import Path

from shared_core.common.answer_runs.batches import append_batches, plan_batches
from shared_core.common.config import ConfigError

from ..common.answer_run import finish_run, open_run
from ..common.experiment import load_experiment
from ..common.prompt import text_prompt
from ..common.sampling import SEED_RULE, batch_seed, check_sampling, generate_sampled, sampling_kwargs
from .results import SAMPLE_COLUMNS, SAMPLES_FILE, STEP, run_readme

KEYS = ("description", "step", "model", "tag", "prompt", "n_samples", "temperature", "top_p", "top_k", "seed", "batch_size",
        "max_new_tokens")
POSITIVE_INTS = ("n_samples", "batch_size", "max_new_tokens")


def load_sample_experiment(name: str | Path) -> dict:
    """The settings of a sample experiment file, the seed and the sampling values checked as well."""
    exp = load_experiment(name, STEP, KEYS, POSITIVE_INTS)
    if isinstance(exp["seed"], bool) or not isinstance(exp["seed"], int):
        raise ConfigError(f"{exp['file'].name}: seed must be an integer")
    try:
        check_sampling(exp["temperature"], exp["top_p"], exp["top_k"])
    except ValueError as e:
        raise ConfigError(f"{exp['file'].name}: {e}") from None
    return exp


def sample_settings(exp: dict) -> dict:
    """The settings a sample run records besides the common ones."""
    return {"n_samples": exp["n_samples"], "temperature": exp["temperature"], "top_p": exp["top_p"],
            "top_k": exp["top_k"], "generate": sampling_kwargs(exp["temperature"], exp["top_p"], exp["top_k"]),
            "seed": exp["seed"], "seed_rule": SEED_RULE}


def sample_items(texts: list[dict], n_samples: int) -> list[tuple[dict, int]]:
    """Every (text, sample index) of the run: text by text, each text's indices 0..n_samples-1."""
    return [(t, j) for t in texts for j in range(n_samples)]


def run_sample(exp_name: str | Path, limit: int | None = None, tag: str | None = None,
               accept_code_change: str | None = None, model=None, tokenizer=None,
               shard: tuple[int, int] | None = None) -> Path:
    """The sampled answers of every distinct text (``limit`` of them with --limit; shard K of N's share with
    ``shard``). ``model``/``tokenizer``: an already loaded model (the tests' tiny one); else the experiment's model is
    loaded. Returns the run folder."""
    exp = load_sample_experiment(exp_name)
    texts, run_dir, done, model, tokenizer = open_run(STEP, exp, limit, tag, accept_code_change, model, tokenizer,
                                                      exp["n_samples"], SAMPLES_FILE, sample_settings(exp), shard)
    if done:
        return run_dir
    prompts = {t["text_id"]: text_prompt(tokenizer, t, exp["prompt"]) for t in texts}

    def sampled(b: int, batch: list[tuple[dict, int]]) -> list[dict]:
        seed = batch_seed(exp["seed"], batch[0][0]["text_id"], batch[0][1])
        out = generate_sampled(model, tokenizer, [prompts[t["text_id"]] for t, _ in batch], seed=seed,
                               max_new_tokens=exp["max_new_tokens"], temperature=exp["temperature"], top_p=exp["top_p"],
                               top_k=exp["top_k"])
        return [{"text_id": t["text_id"], "sample_index": j, "batch_index": b, "batch_seed": seed, "text": s.answer.text,
                 "finish_reason": s.answer.finish_reason, "n_tokens": s.answer.n_tokens, "token_ids": s.answer.token_ids,
                 "token_logp": s.token_logp, "end_logp": s.end_logp} for (t, j), s in zip(batch, out)]

    append_batches(run_dir / SAMPLES_FILE, plan_batches(sample_items(texts, exp["n_samples"]), exp["batch_size"]),
                   lambda it: (it[0]["text_id"], it[1]), sampled, STEP, SAMPLE_COLUMNS,
                   row_key=lambda r: (r["text_id"], r["sample_index"]))
    return finish_run(STEP, run_dir, SAMPLES_FILE, run_readme)
