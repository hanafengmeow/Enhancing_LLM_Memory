"""The greedy step (docs/designdoc.md), ``run_greedy``: for every distinct question text of the run (or of one shard
of it), one greedy reply to the open question (decoding.continue_rows: plain greedy whatever the model's
generation_config holds) and its forward score (common/forward.py), written batch by batch and resumable
(shared_core.common.answer_runs.batches); the same command continues a stopped run and does nothing on a complete one.

Refused: an experiment file with a key missing or unknown or a value out of range; a run folder holding other
settings, model or chat template; a continued run whose code changed in a way that can change its rows (unless
``--accept-code-change``); rows that do not fit the run's plan."""

from __future__ import annotations

from pathlib import Path

from shared_core.common.answer_runs.batches import append_batches, plan_batches
from shared_core.llm.batching import token_ids

from ..common.answer_run import finish_run, open_run, run_scope
from ..common.decoding import GREEDY, continue_rows
from ..common.experiment import load_experiment, with_model
from ..common.forward import forward_scores
from ..common.prompt import text_prompt
from .results import GREEDY_COLUMNS, GREEDY_FILE, STEP, run_readme

KEYS = ("description", "step", "model", "tag", "prompt", "batch_size", "max_new_tokens")
POSITIVE_INTS = ("batch_size", "max_new_tokens")


def run_greedy(exp_name: str | Path, limit: int | None = None, tag: str | None = None,
               accept_code_change: str | None = None, model=None, tokenizer=None,
               shard: tuple[int, int] | None = None, model_key: str | None = None, scope: str | None = None) -> Path:
    """The greedy replies of every distinct text (``limit`` spread over them with --limit; shard K of N's share with
    ``shard``). ``model_key``: --model, a model in place of the file's (experiment.with_model);
    ``scope``: --scope, the texts asked (answer_run.run_scope: required with --model). ``model``/``tokenizer``:
    an already loaded model (the tests' tiny one); else the experiment's model is loaded. Returns the run folder."""
    exp = with_model(load_experiment(exp_name, STEP, KEYS, POSITIVE_INTS), model_key)
    scope = run_scope(model_key, scope)
    texts, run_dir, done, model, tokenizer = open_run(STEP, exp, limit, tag, accept_code_change, model, tokenizer, 1,
                                                      GREEDY_FILE, {"decoding": GREEDY}, shard, scope)
    if done:
        return run_dir

    def answer(b: int, batch: list[dict]) -> list[dict]:
        rows = [token_ids(tokenizer, text_prompt(tokenizer, t, exp["prompt"])) for t in batch]
        replies = continue_rows(model, tokenizer, rows, exp["max_new_tokens"], exp["batch_size"])
        scores = forward_scores(model, tokenizer, [(t["text_id"], r, g.token_ids) for t, r, g in zip(batch, rows, replies)],
                                exp["batch_size"])
        return [{"text_id": t["text_id"], "batch_index": b, "text": g.text, "token_ids": g.token_ids,
                 "finish_reason": g.finish_reason, "stop_token_id": g.stop_token_id, "n_tokens": g.n_tokens, **s}
                for t, g, s in zip(batch, replies, scores)]

    append_batches(run_dir / GREEDY_FILE, plan_batches(texts, exp["batch_size"]), lambda t: (t["text_id"],), answer,
                   STEP, GREEDY_COLUMNS, row_key=lambda r: (r["text_id"],))
    return finish_run(STEP, run_dir, GREEDY_FILE, run_readme)
