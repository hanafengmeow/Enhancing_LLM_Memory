"""The two answer-free pools of candidate answers per paper. Every function takes papers in the gold-free view
(cohort.method_view) and refuses a paper that still carries its gold part.

    starts    the k most likely distinct first answer tokens, each forced and continued greedily (the method)
    ordinary  the paper's first n stored samples as generated (T = 0.7, gen-select's sample run: reused, tokens
              counted; the comparator)

Each candidate: arm, text, finish_reason, prompt_tokens and new_tokens (the work it took; a shared first-token pass is
the paper's ``overhead_tokens``), the start it came from, and ``cue`` (always None: the routes study's third arm is not
part of this experiment; the key stays so that a row equals the tune run's). Ported unchanged from
experimental/routes/arms.py (without the cue arm); added after the code review of 2026-11-25: a start's ``token_ids``
(the forced token and the generated ids its text is decoded from; the stored ordinary samples hold no ids).
"""

from __future__ import annotations

from shared_core.llm.batching import token_ids
from shared_core.prompt import open_prompt

from .cohort import EVAL_KEYS
from .generate import answer_starts, continue_rows
from .results import ORDINARY, STARTS


def _gold_free(papers: list[dict]) -> None:
    for p in papers:
        if any(k in p for k in EVAL_KEYS):
            raise ValueError(f"{p['paper_id']}: a method arm was given the gold part")


def ordinary(tokenizer, papers: list[dict], n: int) -> dict[str, dict]:
    """The first ``n`` stored samples of each paper exactly as generated (text, finish reason), with the tokens they
    took: the question, the generated tokens, and the end-of-turn token when the answer stopped by itself."""
    _gold_free(papers)
    out = {}
    for p in papers:
        q = len(token_ids(tokenizer, open_prompt(tokenizer, p["title"], p["year"])))
        samples = p["ordinary_samples"][:n]
        if len(samples) < n:
            raise ValueError(f"{p['paper_id']}: {len(samples)} stored samples, {n} asked")
        out[p["paper_id"]] = {"overhead_tokens": 0, "candidates": [
            {"arm": ORDINARY, "text": s["text"], "finish_reason": s["finish_reason"], "prompt_tokens": q,
             "new_tokens": s["n_tokens"] + (s["finish_reason"] == "stop"), "start": None, "cue": None,
             "sample_index": s["sample_index"]} for s in samples]}
    return out


def starts(model, tokenizer, papers: list[dict], k: int, max_new_tokens: int, batch_size: int) -> dict[str, dict]:
    """``k`` distinct first tokens per paper (generate.answer_starts), each forced and continued greedily to
    ``max_new_tokens`` answer tokens in all."""
    _gold_free(papers)
    rows = [token_ids(tokenizer, open_prompt(tokenizer, p["title"], p["year"])) for p in papers]
    firsts = answer_starts(model, tokenizer, rows, k, batch_size)
    forced, where = [], []
    for i, (row, chosen) in enumerate(zip(rows, firsts)):
        for s in chosen:
            forced.append(row + [s["token_id"]])
            where.append((i, s))
    gens = continue_rows(model, tokenizer, forced, max_new_tokens - 1, batch_size)
    out = {p["paper_id"]: {"overhead_tokens": len(rows[i]), "candidates": []} for i, p in enumerate(papers)}
    for (i, s), g, row in zip(where, gens, forced):
        out[papers[i]["paper_id"]]["candidates"].append(
            {"arm": STARTS, "text": tokenizer.decode([s["token_id"]] + g.token_ids, skip_special_tokens=True),
             "finish_reason": g.finish_reason, "prompt_tokens": len(row),
             "new_tokens": 1 + g.n_tokens + (g.finish_reason == "stop"), "start": s, "cue": None,
             "token_ids": [s["token_id"]] + g.token_ids})
    return out
