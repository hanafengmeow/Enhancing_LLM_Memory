"""The forward direction on the same examples as the reverse pass: the log probability of a candidate author list as the
answer to the open question about a title, for the paper's own title and for its control titles.

    F_t(a) = log p(a + end of turn | open question about title t)

This is BiPO's convention for the saved scores (bipo/src/bipo/train/batches.py): the question, already in the chat
template, is tokenized alone, the answer alone, the end-of-turn token is appended and scored, nothing else is. BiPO
stored F only under the paper's own title; the control titles are what this module adds, and its own-title scores are
compared with BiPO's (run_forward.py records the differences).
"""

from __future__ import annotations

from shared_core.common.runs import RunConfigError
from shared_core.llm.batching import TURN_END_TOKEN, token_ids

from .continuation import score_spans


def forward_examples(reverse_examples: list[dict], pairs: list[dict], years: dict[str, int], question_of) -> list[dict]:
    """The reverse pass's examples (one per paper, side and title) with the open question about that title:
    ``question_of(title, year)`` is the prompt text (shared_core.prompt.open_prompt with the model's tokenizer). The
    question about a paper's own title must be the pairs file's ``x_text`` byte for byte (the prompt BiPO scored)."""
    x_text = {p["paper_id"]: p["x_text"] for p in pairs}
    out = []
    for e in reverse_examples:
        if e["title_id"] not in years:
            raise RunConfigError(f"no year for paper {e['title_id']}")
        question = question_of(e["title"], years[e["title_id"]])
        if e["own_title"] and question != x_text[e["paper_id"]]:
            raise RunConfigError(f"paper {e['paper_id']}: the open question built here is not the pairs file's x_text")
        out.append({**e, "question": question})
    return out


def score_answers(model, tokenizer, examples: list[dict], *, batch_size: int, device=None) -> list[dict]:
    """Each example plus ``answer_logps`` (one per answer token, the end-of-turn token last), ``sum_logp``,
    ``mean_logp`` and ``n_tokens`` (the end-of-turn token counted). The answer is ``candidate_text``."""
    end = tokenizer.convert_tokens_to_ids(TURN_END_TOKEN)
    if not isinstance(end, int) or end < 0:
        raise RunConfigError(f"the tokenizer has no {TURN_END_TOKEN} token")
    spans = [(e["example_id"], token_ids(tokenizer, e["question"]), token_ids(tokenizer, e["candidate_text"]) + [end])
             for e in examples]
    logps = score_spans(model, tokenizer, spans, batch_size=batch_size, device=device)
    return [{**{k: v for k, v in e.items() if k != "question"}, "answer_logps": lp, "sum_logp": sum(lp),
             "mean_logp": sum(lp) / len(lp), "n_tokens": len(lp)} for e, lp in zip(examples, logps)]


def compare_with_saved(scored: list[dict], pairs: list[dict]) -> dict:
    """The own-title scores against BiPO's saved ones (forward_gold, forward_greedy): how many were compared, the mean
    and the largest absolute difference, and how many differ by more than 0.5 (bf16 batching moves a sum a little; a
    large difference means another prompt or another token convention)."""
    saved = {(p["paper_id"], side): p[f"forward_{side}"] for p in pairs for side in ("gold", "greedy")}
    diffs = [abs(s["sum_logp"] - saved[(s["paper_id"], s["side"])]) for s in scored if s["own_title"]]
    if not diffs:
        raise RunConfigError("no own-title score to compare with BiPO's saved ones")
    return {"compared": len(diffs), "mean_abs_diff": sum(diffs) / len(diffs), "max_abs_diff": max(diffs),
            "over_0.5": sum(d > 0.5 for d in diffs)}
