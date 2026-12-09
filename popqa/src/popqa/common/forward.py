"""The forward score of an answer under the open question (docs/designdoc.md, steps greedy and answer): the log p of
every token the model wrote, then of the end-of-turn token after it, read by one forward pass (decoding.score_spans;
the end position reads the summed probability of every token the chat template ends an answer with,
decoding.turn_end_ids). The answer is scored as the token ids the model wrote, never re-tokenized from its text. A raw
measurement: nothing is picked by it here."""

from __future__ import annotations

from .decoding import score_spans, turn_end_id, turn_end_ids


def forward_scores(model, tokenizer, items: list[tuple[str, list[int], list[int]]], batch_size: int) -> list[dict]:
    """For each ``(id, prompt ids, answer ids)``: ``forward_sum`` and ``forward_mean`` of the log p of the answer's
    tokens and the end-of-turn token, ``score_tokens`` (prompt + answer + 1), and ``token_logps`` (every scored token's
    log p, in order, the end token last)."""
    end, ends = turn_end_id(tokenizer), turn_end_ids(tokenizer)
    spans = [(i, prompt, list(answer) + [end]) for i, prompt, answer in items]
    out = []
    for (_, prompt, target), logps in zip(spans, score_spans(model, tokenizer, spans, batch_size=batch_size, end_ids=ends)):
        out.append({"forward_sum": sum(logps), "forward_mean": sum(logps) / len(logps),
                    "score_tokens": len(prompt) + len(target), "token_logps": logps})
    return out
