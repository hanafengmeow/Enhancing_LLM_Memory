"""The selectors applied alike to every pool: the distinct answers of a pool (by their shown names, gold-free), each
answer's forward score under the plain open question, and one choice question over the pool's distinct answers.

    count          how many of the pool's candidates wrote the answer (no model call)
    forward_sum    log p(answer + end-of-turn | open question), summed over tokens
    forward_mean   the same per token
    choice         the probability of the answer in the choice question, averaged over option orders

An answer with no name (a refusal, an empty text) is never an option; a pool with one distinct answer needs no choice.
Ported unchanged from experimental/routes/selectors.py.
"""

from __future__ import annotations

from shared_core.llm.batching import TURN_END_TOKEN, token_ids
from shared_core.prompt import open_prompt

from .choice import answer_key, option_names
from .generate import score_spans


def distinct(candidates: list[dict]) -> list[dict]:
    """The pool's distinct answers in first-written order: ``{"key", "text", "finish_reason", "count", "members"}``."""
    out, at = [], {}
    for j, c in enumerate(candidates):
        key = answer_key(c["text"], c["finish_reason"])
        if not key:
            continue
        if key not in at:
            at[key] = len(out)
            out.append({"key": list(key), "text": c["text"], "finish_reason": c["finish_reason"], "count": 0, "members": []})
        out[at[key]]["count"] += 1
        out[at[key]]["members"].append(j)
    return out


def forward_scores(model, tokenizer, papers: dict[str, dict], answers: list[tuple[str, str]], batch_size: int) -> list[dict]:
    """For each ``(paper_id, text)``: summed and per-token log p of the text plus the end-of-turn token after the open
    question, the tokens it took, and ``token_logps``: the log p of every scored token in order (the text's tokens, then
    the end-of-turn token), the raw measurement the two scores are computed from."""
    end = tokenizer.convert_tokens_to_ids(TURN_END_TOKEN)
    spans = []
    for k, (pid, text) in enumerate(answers):
        p = papers[pid]
        spans.append((f"{pid}|{k}", token_ids(tokenizer, open_prompt(tokenizer, p["title"], p["year"])),
                      token_ids(tokenizer, text) + [end]))
    out = []
    for (sid, q, t), logps in zip(spans, score_spans(model, tokenizer, spans, batch_size=batch_size)):
        out.append({"forward_sum": sum(logps), "forward_mean": sum(logps) / len(logps), "tokens": len(q) + len(t),
                    "token_logps": logps})
    return out


def choice_items(paper: dict, arm: str, answers: list[dict], max_options: int) -> dict | None:
    """The choice question over a pool's distinct answers, or None with fewer than two different options. Answers are
    taken by count, then first written, up to ``max_options``; an answer whose shown option (the first names, capped,
    "et al.") equals an earlier one's is left out, so two options never look the same."""
    ranked = sorted(range(len(answers)), key=lambda i: (-answers[i]["count"], i))
    index, options, seen = [], [], set()
    for i in ranked:
        shown = option_names(answers[i]["text"], answers[i]["finish_reason"])
        if tuple(shown) in seen:
            continue
        seen.add(tuple(shown))
        index.append(i)
        options.append(shown)
        if len(options) == max_options:
            break
    if len(options) < 2:
        return None
    return {"item_id": f"{paper['paper_id']}|{arm}", "title": paper["title"], "year": paper["year"],
            "answer_index": index, "options": options}
