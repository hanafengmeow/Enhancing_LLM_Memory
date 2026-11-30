"""What is measured on a pool's candidates before any question is asked: each candidate's forward score under the
plain open question, and the distinct author lists of a menu (the pool's first k candidates).

    forward score   log p(answer + end-of-turn | open question) of every token of a candidate's text (a raw
                    measurement: no candidate is picked by it here)
    menu lists      the first k candidates grouped by shared_core.authorship.lists.group_answers: the same people
                    (name order and spelling ignored) are one list, shown as written (gen-select's rule; the user,
                    2026-11-30)

An answer with no name (a refusal, an empty text) is in no list.
"""

from __future__ import annotations

from shared_core.authorship.lists import group_answers, option_text
from shared_core.llm.batching import TURN_END_TOKEN, token_ids
from shared_core.prompt import open_prompt

from .generate import score_spans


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
        out.append({"forward_sum": sum(logps), "forward_mean": sum(logps) / len(logps), "score_tokens": len(q) + len(t),
                    "token_logps": logps})
    return out


def menu_lists(candidates: list[dict], k: int) -> list[dict]:
    """The distinct author lists of a pool's first ``k`` candidates, in the order first written: ``{"list_id",
    "people", "members" (the candidates that wrote it, as their places in the pool), "shown" (the candidate it is shown
    as), "shown_text", "option" (the text a question shows: its names on one line)}``."""
    if len(candidates) < k:
        raise ValueError(f"a menu of {k} candidates, the pool holds {len(candidates)}")
    grouped = group_answers([(c["text"], c["finish_reason"]) for c in candidates[:k]])
    return [{"list_id": i, "people": lst["people"], "members": lst["members"], "shown": lst["shown"],
             "shown_text": lst["shown_text"], "option": option_text(lst["shown_names"])}
            for i, lst in enumerate(grouped["lists"])]
