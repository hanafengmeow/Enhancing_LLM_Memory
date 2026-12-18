"""One greedy answer per paper and its scores: the generation (answer.generate.continue_rows: the forced starts'
decoding, common.decoding.GREEDY, stopped at the generation_config's and the chat template's end tokens) and the
log probabilities of the generated ids (answer.generate.score_spans: one teacher-forced forward pass over the question
followed by the ids, float32 log softmax, logits at the position before each token).

The one rule for the end token and the scored tokens (README.md):

    token_ids    the generated ids before the first stop token; the stop token is not among them, and no pad token
                 is (the question is padded on the left and cut off; generate's padding after a finished row comes
                 after its stop token, where the ids are cut)
    token_logps  the log probability of each id of token_ids, nothing else: n_scored = len(token_ids)
    stop_logp    the stop token's own log probability at its position (the id it wrote, not a sum over end tokens),
                 stored apart; null when the answer was cut at max_new_tokens
    empty        the model wrote the stop token first: token_ids [], token_logps [], n_scored 0, logp_sum 0.0 (the
                 sum over no token), logp_mean null (no token to average), stop_logp a number
"""

from __future__ import annotations

from shared_core.llm.batching import token_ids
from shared_core.prompt import open_prompt

from ..answer.generate import continue_rows, score_spans


def scored_row(model, tokenizer, answered: list[tuple[dict, list[int], object]], batch_index: int,
               batch_size: int) -> list[dict]:
    """The rows (results.GREEDY_COLUMNS) of ``(paper, question ids, Generated)`` triples, each answer's ids and its stop
    token scored after its question (score_spans, every token its own log probability). Refused (ValueError): an answer
    cut by the length limit without a token (it cannot be), a stopped answer without its stop token."""
    spans = []
    for p, q, g in answered:
        stopped = g.finish_reason == "stop"
        if stopped and g.stop_token_id is None:
            raise ValueError(f"{p['paper_id']}: a stopped answer without its stop token")
        if not stopped and not g.token_ids:
            raise ValueError(f"{p['paper_id']}: an answer cut at the length limit with no token")
        spans.append((p["paper_id"], q, list(g.token_ids) + ([g.stop_token_id] if stopped else [])))
    out = []
    for (p, q, g), logps in zip(answered, score_spans(model, tokenizer, spans, batch_size=batch_size)):
        n = len(g.token_ids)
        kept = logps[:n]
        out.append({"paper_id": p["paper_id"], "batch_index": batch_index, "text": g.text, "finish_reason": g.finish_reason,
                    "prompt_tokens": len(q), "token_ids": list(g.token_ids), "stop_token_id": g.stop_token_id,
                    "token_logps": kept, "n_scored": n, "logp_sum": float(sum(kept)),
                    "logp_mean": float(sum(kept)) / n if n else None,
                    "stop_logp": logps[n] if g.finish_reason == "stop" else None})
    return out


def greedy_rows(model, tokenizer, papers: list[dict], batch_index: int, max_new_tokens: int, batch_size: int) -> list[dict]:
    """The greedy answer of each paper (its open question in the model's chat template, from its title and year) and
    its scores, in paper order, every row marked with ``batch_index``."""
    rows = [token_ids(tokenizer, open_prompt(tokenizer, p["title"], p["year"])) for p in papers]
    gens = continue_rows(model, tokenizer, rows, max_new_tokens, batch_size)
    return scored_row(model, tokenizer, list(zip(papers, rows, gens)), batch_index, batch_size)
