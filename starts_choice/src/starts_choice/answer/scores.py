"""Each candidate's forward score under the plain open question: log p(answer + end-of-turn | open question) of every
token of its text. A raw measurement: no candidate is picked by it here."""

from __future__ import annotations

from shared_core.llm.batching import token_ids
from shared_core.prompt import open_prompt

from .generate import score_spans
from ..common.decoding import turn_end_id, turn_end_ids


def forward_scores(model, tokenizer, papers: dict[str, dict], answers: list[tuple[str, str]], batch_size: int) -> list[dict]:
    """For each ``(paper_id, text)``: summed and per-token log p of the text plus the end-of-turn token after the open
    question, the tokens it took, and ``token_logps``: the log p of every scored token in order (the text's tokens, then
    the end-of-turn token), the raw measurement the two scores are computed from. The end-of-turn position reads the
    probability that the answer ends there, summed over every token the chat template ends an answer with
    (common.decoding.turn_end_ids: one token for Qwen and Gemma, so their scores are unchanged; OLMo 3's two, code review
    P2, 2026-12-07)."""
    end = turn_end_id(tokenizer)
    spans = []
    for k, (pid, text) in enumerate(answers):
        p = papers[pid]
        spans.append((f"{pid}|{k}", token_ids(tokenizer, open_prompt(tokenizer, p["title"], p["year"])),
                      token_ids(tokenizer, text) + [end]))
    out = []
    for (sid, q, t), logps in zip(spans, score_spans(model, tokenizer, spans, batch_size=batch_size,
                                                                      end_ids=turn_end_ids(tokenizer))):
        out.append({"forward_sum": sum(logps), "forward_mean": sum(logps) / len(logps), "score_tokens": len(q) + len(t),
                    "token_logps": logps})
    return out
