"""The three answer-free routes, each giving a paper a pool of candidate answers. Every function takes papers in the
gold-free view (cohort.method_view) and refuses a paper that still carries its gold part.

    ordinary  the paper's first n stored samples as generated (T = 0.7, gen-select's sample run: reused, tokens counted)
    starts    the k most likely distinct first answer tokens, each forced and continued greedily
    cues      n cues sampled from the cue request, then the open question answered greedily after each cue

Each candidate: arm, text, finish_reason, prompt_tokens and new_tokens (the work it took; a shared first-token pass is
the paper's ``overhead_tokens``), and the start or the cue it came from.
"""

from __future__ import annotations

from shared_core.llm.batching import token_ids

from .choice import after_cue_prompt, cue_prompt, question_prompt
from .cohort import EVAL_KEYS
from .generate import Sampling, answer_starts, continue_rows


def _gold_free(papers: list[dict]) -> None:
    for p in papers:
        if any(k in p for k in EVAL_KEYS):
            raise ValueError(f"{p['paper_id']}: a method arm was given the gold or evaluation part")


def ordinary(tokenizer, papers: list[dict], n: int) -> dict[str, dict]:
    """The first ``n`` stored samples of each paper exactly as generated (text, finish reason), with the tokens they
    took: the question, the generated tokens, and the end-of-turn token when the answer stopped by itself."""
    _gold_free(papers)
    out = {}
    for p in papers:
        q = len(token_ids(tokenizer, question_prompt(tokenizer, p["title"], p["year"])))
        samples = p["ordinary_samples"][:n]
        if len(samples) < n:
            raise ValueError(f"{p['paper_id']}: {len(samples)} stored samples, {n} asked")
        out[p["paper_id"]] = {"overhead_tokens": 0, "candidates": [
            {"arm": "ordinary", "text": s["text"], "finish_reason": s["finish_reason"], "prompt_tokens": q,
             "new_tokens": s["n_tokens"] + (s["finish_reason"] == "stop"), "start": None, "cue": None,
             "sample_index": s["sample_index"]} for s in samples]}
    return out


def starts(model, tokenizer, papers: list[dict], k: int, max_new_tokens: int, batch_size: int) -> dict[str, dict]:
    """``k`` distinct first tokens per paper (generate.answer_starts), each forced and continued greedily to
    ``max_new_tokens`` answer tokens in all."""
    _gold_free(papers)
    rows = [token_ids(tokenizer, question_prompt(tokenizer, p["title"], p["year"])) for p in papers]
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
            {"arm": "starts", "text": tokenizer.decode([s["token_id"]] + g.token_ids, skip_special_tokens=True),
             "finish_reason": g.finish_reason, "prompt_tokens": len(row),
             "new_tokens": 1 + g.n_tokens + (g.finish_reason == "stop"), "start": s, "cue": None})
    return out


def cues(model, tokenizer, papers: list[dict], n: int, cue_request: str, cue_tokens: int, sampling: Sampling, seed: int,
         max_new_tokens: int, batch_size: int) -> dict[str, dict]:
    """``n`` sampled cues per paper (at most ``cue_tokens`` tokens), then the open question answered greedily after
    each cue in the same conversation."""
    _gold_free(papers)
    cue_rows, where = [], []
    for i, p in enumerate(papers):
        row = token_ids(tokenizer, cue_prompt(tokenizer, p["title"], p["year"], cue_request))
        for _ in range(n):
            cue_rows.append(row)
            where.append(i)
    cue_gens = continue_rows(model, tokenizer, cue_rows, cue_tokens, batch_size, sampling, seed)
    answer_rows = [token_ids(tokenizer, after_cue_prompt(tokenizer, papers[i]["title"], papers[i]["year"], cue_request, c.text))
                   for i, c in zip(where, cue_gens)]
    answers = continue_rows(model, tokenizer, answer_rows, max_new_tokens, batch_size)
    out = {p["paper_id"]: {"overhead_tokens": 0, "candidates": []} for p in papers}
    for i, c, a, crow, arow in zip(where, cue_gens, answers, cue_rows, answer_rows):
        out[papers[i]["paper_id"]]["candidates"].append(
            {"arm": "cues", "text": a.text, "finish_reason": a.finish_reason,
             "prompt_tokens": len(crow) + len(arow), "new_tokens": c.n_tokens + (c.finish_reason == "stop") + a.n_tokens
             + (a.finish_reason == "stop"), "start": None, "cue": {"text": c.text, "finish_reason": c.finish_reason}})
    return out
