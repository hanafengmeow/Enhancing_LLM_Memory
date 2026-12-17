"""The answer step (docs/designdoc.md), ``run_answer``: for every distinct question text of the run (or of one shard
of it), the ``n_candidates`` most likely distinct first answer tokens of the open question (decoding.answer_starts),
each forced and continued greedily to ``max_new_tokens`` tokens in all (decoding.continue_rows), and each candidate's
forward score (common/forward.py), written batch by batch and resumable (shared_core.common.answer_runs.batches): the
same command continues a stopped run and does nothing on a complete one. The model only generates here: nothing is
judged, grouped, picked or scored against the gold answers.

Refused: an experiment file with a key missing or unknown or a value out of range (max_new_tokens below 2: the forced
start is the first token); a text with fewer distinct starts than asked; a run folder holding other settings, model or
chat template; a continued run whose code changed in a way that can change its rows (unless ``--accept-code-change``);
rows that do not fit the run's plan."""

from __future__ import annotations

from pathlib import Path

from shared_core.common.answer_runs.batches import append_batches, plan_batches
from shared_core.common.answer_runs.rows import check_row
from shared_core.common.config import ConfigError
from shared_core.common.runs import RunConfigError
from shared_core.llm.batching import token_ids

from ..common.answer_run import finish_run, open_run, run_scope
from ..common.decoding import GREEDY, answer_starts, continue_rows
from ..common.experiment import load_experiment, with_model
from ..common.forward import forward_scores
from ..common.prompt import text_prompt
from .results import ANSWER_COLUMNS, CANDIDATE_COLUMNS, CANDIDATES_FILE, STEP, run_readme

KEYS = ("description", "step", "model", "tag", "prompt", "n_candidates", "batch_size", "max_new_tokens")
POSITIVE_INTS = ("n_candidates", "batch_size", "max_new_tokens")


def load_answer_experiment(name: str | Path) -> dict:
    exp = load_experiment(name, STEP, KEYS, POSITIVE_INTS)
    if exp["max_new_tokens"] < 2:
        raise ConfigError(f"{exp['file'].name}: max_new_tokens must be at least 2 (the forced start is the first token)")
    return exp


def candidates_of(model, tokenizer, rows: list[list[int]], k: int, max_new_tokens: int, batch_size: int) -> list[list[dict]]:
    """For each prompt row its ``k`` candidates (CANDIDATE_COLUMNS), most likely start first."""
    firsts = answer_starts(model, tokenizer, rows, k, batch_size)
    short = [i for i, f in enumerate(firsts) if len(f) != k]
    if short:
        raise RunConfigError(f"{len(short)} questions have fewer than {k} distinct first tokens")
    forced, where = [], []
    for i, (row, chosen) in enumerate(zip(rows, firsts)):
        for j, s in enumerate(chosen):
            forced.append(row + [s["token_id"]])
            where.append((i, j, s))
    gens = continue_rows(model, tokenizer, forced, max_new_tokens - 1, batch_size)
    ids = [[s["token_id"]] + g.token_ids for (_, _, s), g in zip(where, gens)]
    scores = forward_scores(model, tokenizer, [(f"{i}|{j}", rows[i], t) for (i, j, _), t in zip(where, ids)], batch_size)
    out = [[] for _ in rows]
    for (i, j, s), g, t, sc in zip(where, gens, ids, scores):
        out[i].append({"candidate": j, "start": s, "text": tokenizer.decode(t, skip_special_tokens=True), "token_ids": t,
                       "finish_reason": g.finish_reason, "stop_token_id": g.stop_token_id, "n_tokens": len(t), **sc})
    return out


def run_answer(exp_name: str | Path, limit: int | None = None, tag: str | None = None,
               accept_code_change: str | None = None, model=None, tokenizer=None,
               shard: tuple[int, int] | None = None, model_key: str | None = None, scope: str | None = None) -> Path:
    """The candidates of every distinct text (``limit`` spread over them with --limit; shard K of N's share with
    ``shard``). ``model_key``: --model, a model in place of the file's (experiment.with_model);
    ``scope``: --scope, the texts asked (answer_run.run_scope: required with --model). ``model``/``tokenizer``:
    an already loaded model (the tests' tiny one); else the experiment's model is loaded. Returns the run folder."""
    exp = with_model(load_answer_experiment(exp_name), model_key)
    scope = run_scope(model_key, scope)
    texts, run_dir, done, model, tokenizer = open_run(STEP, exp, limit, tag, accept_code_change, model, tokenizer, 1,
                                                      CANDIDATES_FILE, {"n_candidates": exp["n_candidates"],
                                                                        "decoding": GREEDY}, shard, scope)
    if done:
        return run_dir

    def answer(b: int, batch: list[dict]) -> list[dict]:
        rows = [token_ids(tokenizer, text_prompt(tokenizer, t, exp["prompt"])) for t in batch]
        cands = candidates_of(model, tokenizer, rows, exp["n_candidates"], exp["max_new_tokens"], exp["batch_size"])
        return [{"text_id": t["text_id"], "batch_index": b, "prompt_tokens": len(r),
                 "candidates": [check_row(c, CANDIDATE_COLUMNS, f"{CANDIDATES_FILE} candidates") for c in cs]}
                for t, r, cs in zip(batch, rows, cands)]

    append_batches(run_dir / CANDIDATES_FILE, plan_batches(texts, exp["batch_size"]), lambda t: (t["text_id"],), answer,
                   STEP, ANSWER_COLUMNS, row_key=lambda r: (r["text_id"],))
    return finish_run(STEP, run_dir, CANDIDATES_FILE, run_readme)
